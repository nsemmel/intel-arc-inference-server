// Qwen4ExpEngine::prefill and its accessors - the only Qwen4ExpEngine members not compiled into b70_qwen4exp_runtime
// (qwen4exp_engine.h says why: KolibriEngine's arrangement, kolibri_prefill_engine.cc).
//
// **One card:** each chunk is device 0's walk (qwen4exp_prefill.cc) on its immediate list, then a wait; two consecutive
// chunks that fit the walk's rows together (a block hook's cut below a chunk's width) are one pass of two runs.
// **Two cards** (pieces, as for decode): device 0's list runs the embedding and layers
// [0, s) and ends with combine _Y_NN (the chunk's materialised H), then a device-to-device copy of H [C][10240] into
// the prefill link's landing buffer on device 1 and a barrier signalling the link's cross-device event; device 1's
// list waits on the event, copies H into its own scratch and runs layers [s, L) (nothing pending: _X). The host resets
// the event per chunk, appends both lists and waits on device 1 with a bound (PipelineOptions::prefill_timeout_ms); a
// lost hand-off host-signals the event (device 1's list drains on garbage instead of holding the device), throws
// naming it and marks the engine until reset() (PipelineEngine's rule). The last chunk's head runs on device 1, then
// the Control mirror (device 1's block into device 0's).
//
// **The overlap (pipeline in this engine's terms).** Device 0 runs chunk j + 1 while
// device 1 runs chunk j. Every per-chunk input the host writes is doubled and chunk j's sits at slot j % kPfDepth: the
// ids (s.ids), each device's chunk Control (the walk's kernels read pos / n_active there, never the device's own
// block), the head's chunk Control, the injected rows, and the link (its landing buffer and its event). The host's
// order, per chunk j: [j >= 1: wait device 0 to finish j - 1 (its list's wait is for everything appended)], write
// chunk j's slot, append device 0's chunk j; [j >= 1: wait device 1 to finish j - 1], append device 1's chunk j,
// [then chunk j - 1's block hooks]. So device 0 runs chunk j while device 1 runs j - 1, and nothing of a slot is
// rewritten, nor its event reset, while chunk j - 2 still reads or signals it. The hooks run while both devices are
// inside chunk j: each device's walk copies its state runs at a snapshot point into a host shadow (shadow_copies, on
// its list), save_state reads the whole state there (pf_shadow_), and the KV rows save_kv reads are final (chunk j
// writes later positions; its copies go on the read ahead's copy-engine list). One card hooks the same way: chunk j's
// hooks beside chunk j + 1. A hook that throws drains the lists and marks the engine broken (reset() first): the
// devices are past its point. Each walk runs the same launches in the same order on its own device as before, so the
// result is the sequential form's, bitwise.
//
// **Pairs.** On two cards each device walks the chunks in pairs (2p, 2p + 1) a layer at a time
// (prefill_pair_pp), so each layer's copy of its host-memory experts into the read ahead serves both chunks - tp's
// arrangement. The overlap above then runs per pair: device 0 runs pair p while device 1 runs pair p - 1. Chunk j's
// slot is still j % kPfDepth (its place in its pair), but a device's slots are written right before that device's
// half of the pair is appended (its lists idle): device 0's for pair p after it finished p - 1, device 1's after it
// finished p - 1 - device 1 may still read its slots of pair p - 1 while device 0 runs pair p. Device 0's hand-off
// (H into the two landing buffers, their events) is appended after its walk only once device 1 has finished pair
// p - 1, whose copies out of those buffers it would overwrite. The block hooks of pair p - 1 run beside pair p: at its
// end when that is a block end before the prompt's, and inside it at the prompt's last block end or the last chunk
// start kPrefillTail back (tp's points: the walk copies the state there before the pair's second chunk's layers).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/error.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/int8.h"
#include "runtime/prefill/kernels.h"
#include "runtime/prefill/profile.h"
#include "runtime/prefill_chunks.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_prefill.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace runtime::qwen4exp {

struct Qwen4ExpPrefillState {
  struct Dev {
    prefill::Context cx;
    prefill::KernelCache kc;
    Qwen4ExpPrefillScratch s;
    std::unique_ptr<prefill::Int8State> i8;   // desc.pf_int8: the int8 walk's state (s.i8)
    std::unique_ptr<l0::Mem> inj[kPfDepth];   // host USM [qsa layers][rows][kListRow] a slot: the injected rows (lazy)
    std::unique_ptr<l0::Mem> mtp_R;   // the last device with the MTP head: the head pass's R rows
    l0::Mem ctl;                      // host [kPfDepth] Control: the chunks' Controls
    std::unique_ptr<l0::Mem> hctl;    // the last device with the MTP head: host [kPfDepth] Control, the head's
    std::unique_ptr<Q4PfRingState> ring;   // the host-memory experts read ahead (null: no expert table)
    std::unique_ptr<Q4LendState> lend;     // the scratch lent to the tier between prefills (with the ring)
    // two devices: the pair's first chunk's own residual rows, inject weights and MoE output (pf_pair_bytes)
    std::unique_ptr<l0::Mem> H1, inj1, y1;
    Q4PfOwnRows own;
    Dev(l0::Context& c, const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows)
        : cx(c), kc(c), s(c, d, max_len, rows), ctl(c, l0::MemKind::Host, kPfDepth * sizeof(Control)) {}
    Control* ctl_at(uint32_t k) { return ctl.as<Control>() + k; }
    uint32_t* ids_at(uint32_t k) { return s.ids.as<uint32_t>() + size_t(k) * s.rows; }
  };
  static_assert(gs::buffers_problem<l0::Mem, Dev, PfDevDeviceSizes, PfDevHostSizes>().empty(),
                gs::buffers_problem<l0::Mem, Dev, PfDevDeviceSizes, PfDevHostSizes>());
  std::vector<std::unique_ptr<Dev>> dev;
  std::unique_ptr<PipelineLink> link[kPfDepth];   // two devices: at chunk size (pf_landing_layout), one a slot
  // with a block hook (host, lazy): the state at a snapshot point, save_state's image; a chunk or pair has up to two
  // points and its hooks run beside the next one's, which writes the other two
  std::unique_ptr<l0::Mem> shadow[4];
  uint32_t last = 0;                              // the last chunk's slot (read_prefill_selection's injected rows)
  // prefill_runs' Controls a device (host, lazy): the passes', then a part's and its head's a part
  [[=gs::Outside("host memory: the passes' Controls")]] std::unique_ptr<l0::Mem> pass_ctl[2];
  uint32_t walk = 0;                              // the last prefill's walk rows (the accessors' pitch)
  uint64_t timeout_ns = 0;
  void signal_links() {
    for (auto& l : link)
      if (l) l->event->host_signal();
  }
  ~Qwen4ExpPrefillState() {   // never free a scratch under a running list
    signal_links();
    for (auto& d : dev) {
      try {
        d->cx.wait_for(timeout_ns);
      } catch (...) {
      }
    }
  }
  // reset()'s hook: release a list waiting on a hand-off that will not come; true when every list is idle.
  bool settle() {
    signal_links();
    bool ok = true;
    for (auto& d : dev) ok = d->cx.wait_for(timeout_ns) && ok;
    for (auto& l : link)
      if (l) l->event->host_reset();
    return ok;
  }
};
// the state's own allocation - device 0's state runs at a pair's end, host memory (outside the plan), written
// at the block end before save_state reads it.
struct PfStateSizes {
  [[=gs::scratch]] size_t shadow = 0;
};
static_assert(gs::buffers_problem<l0::Mem, Qwen4ExpPrefillState, PfStateSizes>().empty(),
              gs::buffers_problem<l0::Mem, Qwen4ExpPrefillState, PfStateSizes>());

namespace {
void destroy_prefill(Qwen4ExpPrefillState* p) { delete p; }
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::prefill: " + what);
}
}  // namespace

void Qwen4ExpEngine::prepare_prefill() {
  if (pf_) return;
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t rows = model_.pf_rows;   // the planner's chunk rows (kPfC or kPfCWide; a --prefill-chunk past it its own)
  // A missing binary is named here, before anything is allocated or appended (the decode capture's rule); the head's
  // binaries are decode's, which the capture already checked. A wider scratch also walks the narrower widths
  // (prefill_chunk).
  for (const uint32_t w : {kPfC, std::min(rows, kPfCWide), rows})
    for (const std::string& v :
         kernels::qwen4exp::kv8_variants(
             kernels::qwen4exp::prefill_variants(d, model_.ple.scale == loader::Q4PleScale::Bf16, w), d.kv8))
      require(std::ifstream(kernels::path(v)).good(),
              v + " is not compiled (" + kernels::path(v) + "): build with B70_Q4EXP=ON");
  if (d.pf_int8)   // the int8 walk
    for (const std::string& v : kernels::qwen4exp::pf_int8_variants(d))
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
  if (q().mtp)   // the head's pass per chunk, at each walk width
    for (const uint32_t w : {kPfC, std::min(rows, kPfCWide), rows})
      for (const std::string& v : kernels::qwen4exp::kv8_variants(
               kernels::qwen4exp::mtp_prefill_variants(w, kernels::qwen4exp::shapes(d)), d.kv8))
        require(std::ifstream(kernels::path(v)).good(),
                v + " is not compiled (" + kernels::path(v) + "): build with B70_Q4EXP=ON and B70_MTP=ON");
  if (pooled(d))   // several requests: the walk's KV binaries are the paged twins
    for (const std::string& v : kernels::qwen4exp::pool_variants(d.kv8, false, q().mtp != nullptr, false, kernels::qwen4exp::shapes(d)))
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
  auto* ps = new Qwen4ExpPrefillState();
  pf_ = std::unique_ptr<Qwen4ExpPrefillState, void (*)(Qwen4ExpPrefillState*)>(ps, &destroy_prefill);
  ps->timeout_ns = uint64_t(opt_.prefill_timeout_ms) * 1000000ull;
  ps->walk = rows;
  for (uint32_t i = 0; i < devices(); ++i)
    ps->dev.push_back(std::make_unique<Qwen4ExpPrefillState::Dev>(stage_ctx(i), d, max_len_, rows));
  if (devices() == 2)
    for (auto& l : ps->link)
      l = std::make_unique<PipelineLink>(stage_ctx(0), stage_ctx(1), pf_landing_layout(d, rows), opt_.host_landing);
  if (q().mtp) {
    ps->dev[devices() - 1]->mtp_R = std::make_unique<l0::Mem>(stage_ctx(devices() - 1), l0::MemKind::Device,
                                                              pf_dev_sizes(d, rows, true, false).mtp_R);
    ps->dev[devices() - 1]->hctl =
        std::make_unique<l0::Mem>(stage_ctx(devices() - 1), l0::MemKind::Host, kPfDepth * sizeof(Control));
  }
  for (uint32_t i = 0; i < devices(); ++i) {
    Qwen4ExpPrefillState::Dev& D = *ps->dev[i];
    prepare_hc_slabs(stage_ctx(i), D.cx, D.kc, d, model_.parts[i], model_.hc_slab_bytes[i]);
    D.kc.silu_table(D.cx);   // the expert gate||up's SiLU table, written once outside any chunk
    if (devices() == 2) {
      const PfDevDeviceSizes ds = pf_dev_sizes(d, rows, false, true);
      D.H1 = std::make_unique<l0::Mem>(stage_ctx(i), l0::MemKind::Device, ds.H1);
      D.inj1 = std::make_unique<l0::Mem>(stage_ctx(i), l0::MemKind::Device, ds.inj1);
      D.y1 = std::make_unique<l0::Mem>(stage_ctx(i), l0::MemKind::Device, ds.y1);
      D.own = {D.H1->ptr(), D.inj1->ptr(), D.y1->ptr()};
    }
    if (d.pf_int8) {
      D.i8 = prepare_pf_int8(stage_ctx(i), D.cx, D.kc, model_.parts[i], d, rows);
      D.s.i8 = D.i8.get();
    }
    prepare_mixer_slabs(stage_ctx(i), D.cx, D.kc, model_.parts[i], model_.mixer_slab_bytes[i], D.i8.get());
    D.ring = make_pf_ring(stage_ctx(i), model_.parts[i], d);
    if (!D.ring) continue;
    // a scratch wider than kPfC rows: first the far tails - each buffer past what a kPfCWide-row walk writes (a
    // scratch wider than that) - then the tails, each buffer past what a kPfC-row walk writes up
    // to the far tail (the prompt-only rows' too: the residual rows, the indexer's queries, a||b's sums, the pair's own
    // rows; not the selection rows or the scores, which the accessors read after the call) - then the rest as at kPfC
    // (lend_tail_regions)
    const auto walk_bytes = [&](uint32_t w) -> std::vector<std::pair<const l0::Mem*, size_t>> {
      const PrefillSizes n = prefill_sizes(d, max_len_, w);
      std::vector<std::pair<const l0::Mem*, size_t>> b = {
          {&D.s.xg, n.xg},           {&D.s.h, n.h},     {&D.s.partials, n.partials}, {&D.s.slab, n.slab},
          {&D.s.gdn, n.gdn},         {&D.s.o, n.o},     {&D.s.q16, n.q16},           {&D.s.attn_out, n.attn_out},
          {&D.s.idx_f32, n.idx_f32}, {&D.s.xn, n.xn},   {&D.s.x, n.x},               {&D.s.down_f32, n.down_f32},
          {&D.s.y, n.y},             {&D.s.H, n.H},     {&D.s.idx_q, n.idx_q},       {&D.s.ab, n.ab},
          {&D.s.logits, n.logits}};
      if (D.H1) {
        const PfDevDeviceSizes p = pf_dev_sizes(d, w, false, true);
        b.insert(b.end(), {{D.H1.get(), p.H1}, {D.inj1.get(), p.inj1}, {D.y1.get(), p.y1}});
      }
      return b;
    };
    const std::vector<std::pair<const l0::Mem*, size_t>> narrow = walk_bytes(kPfC),
                                                         mid = walk_bytes(std::min(rows, kPfCWide));
    std::vector<Q4WalkBytes> bufs;
    for (size_t k = 0; k < narrow.size(); ++k) bufs.push_back({narrow[k].first, narrow[k].second, mid[k].second});
    D.lend = std::make_unique<Q4LendState>(stage_ctx(i), model_.parts[i], d, model_.tier,
                                           lend_tail_regions(bufs, lend_regions(D.s, D.ring.get())), D.ring->list);
    D.ring->plan_levels(D.lend->at);   // the read ahead copies only what the prompt's level leaves on the host
    if (D.lend->experts() > 0) {
      const loader::Q4DevicePart& p = model_.parts[i];
      size_t res = 0;
      for (uint32_t l = p.first; l < p.end; ++l) res += model_.tier.n_vram(l);
      const double all = double(p.end - p.first) * d.experts;
      std::fprintf(stderr, "experts: device %u lends its idle prefill scratch to %u more experts between prefills "
                   "(resident f %.3f -> %.3f while decoding; %u of them stay through a prompt under %u ids, %u through "
                   "one walked at %u rows)\n", i, D.lend->experts(), res / all, (res + D.lend->experts()) / all,
                   D.lend->kept_experts(), kPfRingMinRows, D.lend->tail_experts(), kPfC);
    }
    // lent from the load on: a first prompt (and a decode before it) holds what every later one does
    D.lend->fill_now();
    if (pooled(d)) {   // several requests: each one's own buffers lent too while it is idle (all of them at the load)
      uint32_t more = 0;
      for (const std::unique_ptr<Seq>& r : seqs_) {
        std::vector<Q4LendState::Region> rg;
        for (const auto& [ptr, bytes] : seq_buffers(*r, i).lend_regions()) rg.push_back(Q4LendState::Region{ptr, bytes});
        r->lend_group.resize(devices(), kNoGroup);
        r->lend_group[i] = D.lend->add_request(rg);
        if (r.get() == &q()) continue;   // the selected request: its prompt runs next (prefill prepares the scratch)
        D.lend->lend_request(r->lend_group[i]);
        r->lent = true;
        more += D.lend->request_experts(r->lend_group[i]);
      }
      std::fprintf(stderr, "experts: device %u lends each idle request's own buffers to %u more experts in all (%u "
                   "requests; a request takes its own back at its first call)\n", i, more, uint32_t(seqs_.size()));
    }
    for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
      if (r->cpu) r->cpu->set_rows(i, D.lend->rows());
  }
  pf_lend_ = [this, ps](bool apply) {
    bool due = false;
    for (uint32_t i = 0; i < ps->dev.size(); ++i)
      if (Q4LendState* L = ps->dev[i]->lend.get()) {
        due = due || L->ready();
        if (!apply) continue;
        const bool was = L->all_lent();
        L->lend();
        if (!was && L->all_lent())
          for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
            if (r->cpu) r->cpu->set_rows(i, L->rows());
      }
    return due;
  };
  pf_unlend_ = [this, ps] {   // as the load left them: every lent expert's row back, then the fill the load ran
    for (uint32_t i = 0; i < ps->dev.size(); ++i)
      if (Q4LendState* L = ps->dev[i]->lend.get()) {
        L->reclaim(true, kPfCMax);
        L->fill_now();
        for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
          if (r->cpu) r->cpu->set_rows(i, L->rows());
      }
  };
  pf_dev_bytes_.assign(devices(), 0);
  pf_bytes_ = 0;
  for (uint32_t i = 0; i < devices(); ++i) {
    size_t link = 0;
    for (auto& l : ps->link) link += l ? l->bytes(i) : 0;
    const Qwen4ExpPrefillState::Dev& D = *ps->dev[i];
    // the device's own allocations beside the scratch (PfDevDeviceSizes: the pair's rows, the head's R rows).
    const size_t pair = D.H1 ? D.H1->size() + D.inj1->size() + D.y1->size() : 0;
    pf_dev_bytes_[i] = D.s.bytes() + link + gs::buffer_bytes<l0::Mem, PfDevDeviceSizes>(D) +
                       (D.ring ? pf_ring_bytes(d, D.ring->buffer) : 0) + (D.i8 ? D.i8->bytes() : 0) + model_.mixer_slab_bytes[i] +
                       model_.hc_slab_bytes[i];
    pf_bytes_ += pf_dev_bytes_[i];
    contract_assert(ps->dev[i]->s.bytes() == prefill_sizes(d, max_len_, rows).total());   // prefill_sizes()'s scratch
    contract_assert(!ps->link[0] || link == (opt_.host_landing ? 0 : pf_link_bytes(d, i, rows)));   // pf_link_bytes()'s
                                                                                                  // link (host: none)
    contract_assert(!D.H1 || pair == pf_pair_bytes(d, rows));                            // pf_pair_bytes()'s rows
    contract_assert(!D.i8 || D.i8->bytes() <= pf_int8_bytes(d, rows));                   // within pf_int8_bytes()
  }
  pf_settle_ = [ps] { return ps->settle(); };
}

void Qwen4ExpEngine::claim() {
  if (!q().lent) return;
  const std::unique_lock alone(run_mu_);
  for (uint32_t i = 0; i < pf_->dev.size(); ++i) {
    if (q().lend_group[i] == kNoGroup) continue;
    Q4LendState& L = *pf_->dev[i]->lend;
    L.reclaim_request(q().lend_group[i]);
    for (const auto& [ptr, bytes] : stage_buffers(i).lend_regions()) stage_imm(i).fill(ptr, 0, bytes);
    for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
      if (r->cpu) r->cpu->set_rows(i, L.rows());
  }
  q().lent = false;
}

void Qwen4ExpEngine::lend_idle() {
  if (q().lent || q().lend_group.empty()) return;
  const std::unique_lock alone(run_mu_);
  for (uint32_t i = 0; i < pf_->dev.size(); ++i) {
    if (q().lend_group[i] == kNoGroup) continue;
    Q4LendState& L = *pf_->dev[i]->lend;
    L.lend_request(q().lend_group[i]);
    for (const std::unique_ptr<Seq>& r : seqs_)
      if (r->cpu) r->cpu->set_rows(i, L.rows());
  }
  q().lent = true;
}

double Qwen4ExpEngine::read_host_experts() {
  prepare_prefill();
  const auto t0 = std::chrono::steady_clock::now();
  for (auto& D : pf_->dev)
    if (D->ring) D->ring->read_all();
  for (auto& D : pf_->dev)
    if (D->ring) ZE_CHECK(zeCommandListHostSynchronize(D->ring->list, UINT64_MAX));
  // the read went through the read ahead's buffers, which hold experts lent since the load (the kept regions): every
  // copy outside the tails again, or those experts would be read from whatever the last layer's misses left there
  for (uint32_t i = 0; i < pf_->dev.size(); ++i)
    if (Q4LendState* L = pf_->dev[i]->lend.get()) {
      L->reclaim(true, kPfC);
      L->fill_now();
      for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
        if (r->cpu) r->cpu->set_rows(i, L->rows());
    }
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

size_t Qwen4ExpEngine::prefill_launches(uint32_t dev) const {
  return pf_ && dev < pf_->dev.size() ? pf_->dev[dev]->cx.launches() : 0;
}
size_t Qwen4ExpEngine::prefill_launches() const {
  size_t n = 0;
  for (uint32_t i = 0; i < devices(); ++i) n += prefill_launches(i);
  return n;
}

std::vector<uint32_t> Qwen4ExpEngine::read_prefill_routes() {
  require(bool(pf_), "read_prefill_routes before the first prefill");
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t rows = pf_->walk;
  std::vector<uint32_t> v(size_t(d.layers) * rows * kRouteWords, 0);
  for (uint32_t i = 0; i < devices(); ++i) {
    Qwen4ExpPrefillState::Dev& D = *pf_->dev[i];
    require(D.cx.wait_for(pf_->timeout_ns), "device " + std::to_string(i) + "'s prefill list is still running");
    const uint32_t first = model_.placement.first(i), n = model_.placement.count(i);
    stage_imm(i).copy(v.data() + pf_route_at(first, rows) / 4,
                      static_cast<const uint8_t*>(D.s.routes.ptr()) + pf_route_at(first, rows),
                      size_t(n) * rows * kRouteWords * 4);
  }
  return v;
}

std::vector<uint32_t> Qwen4ExpEngine::read_prefill_selection(uint32_t layer) {
  require(bool(pf_), "read_prefill_selection before the first prefill");
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer))
    throw std::out_of_range("read_prefill_selection: layer " + std::to_string(layer) + " is not a QSA layer");
  const uint32_t qi = d.qsa_before(layer), dev = model_.placement.device_of(layer);
  Qwen4ExpPrefillState::Dev& D = *pf_->dev[dev];
  require(D.cx.wait_for(pf_->timeout_ns), "device " + std::to_string(dev) + "'s prefill list is still running");
  const uint32_t rows = pf_->walk;
  std::vector<uint32_t> v(size_t(rows) * kListRow);
  if (injected_ && D.inj[pf_->last])
    std::memcpy(v.data(), static_cast<const uint8_t*>(D.inj[pf_->last]->ptr()) + pf_list_at(qi, rows), v.size() * 4);
  else
    stage_imm(dev).copy(v.data(), static_cast<const uint8_t*>(D.s.lists.ptr()) + pf_list_at(qi, rows), v.size() * 4);
  return v;
}

std::vector<float> Qwen4ExpEngine::read_prefill_last_qsa_scores() {
  require(bool(pf_), "read_prefill_last_qsa_scores before the first prefill");
  const model::Qwen4ExpDesc& d = model_.desc;
  uint32_t last = d.layers;
  for (uint32_t l = 0; l < d.layers; ++l)
    if (d.is_qsa(l)) last = l;
  if (last == d.layers) throw std::out_of_range("read_prefill_last_qsa_scores: no QSA layer is loaded");
  const uint32_t dev = model_.placement.device_of(last);
  Qwen4ExpPrefillState::Dev& D = *pf_->dev[dev];
  require(D.cx.wait_for(pf_->timeout_ns), "device " + std::to_string(dev) + "'s prefill list is still running");
  std::vector<float> v(size_t(pf_->walk) * (max_len_ / d.idx_compress));
  stage_imm(dev).copy(v.data(), D.s.scores.ptr(), v.size() * 4);
  return v;
}

void Qwen4ExpEngine::prefill(const std::vector<uint32_t>& ids, uint32_t chunk) {
  claim();
  q().rows_at = kNoRows;   // the prompt's head writes its own logits
  const std::unique_lock alone(run_mu_);   // no other request's step while the scratch is the prefill's
  prefilling_ = this;                      // the block hook's snapshots on this thread: already held
  const struct Done {
    ~Done() { prefilling_ = nullptr; }
  } done;
  const model::Qwen4ExpDesc& d = model_.desc;
  if (q().broken) throw std::runtime_error("pipeline: a hand-off failed earlier in this session; reset() first");
  require(!ids.empty(), "no ids");
  if (chunk == 0) chunk = prefill_chunk(ids.size());
  require(chunk <= model_.pf_rows, "chunk " + std::to_string(chunk) + " exceeds the prefill scratch's " +
                                       std::to_string(model_.pf_rows) + " rows");
  // the walk's rows: a chunk of up to kPfC rows walks as on a kPfC scratch (the tails' experts stay lent), one of up to
  // kPfCWide as on a kPfCWide scratch (the far tails' stay)
  const uint32_t wrows = chunk <= kPfC ? kPfC : chunk <= kPfCWide ? std::min(model_.pf_rows, kPfCWide) : model_.pf_rows;
  for (uint32_t id : ids)
    require(id < d.vocab, "id " + std::to_string(id) + " is outside the vocabulary (" + std::to_string(d.vocab) +
                              " rows) - pf_embed_gather has no debug_flag channel, so the host is the only bound");
  const uint32_t base = stage_control(devices() - 1)->pos;
  require(size_t(base) + ids.size() <= max_len_,
          "pos " + std::to_string(base) + " + " + std::to_string(ids.size()) + " ids exceeds max_len " +
              std::to_string(max_len_) + " - the KV, the indexer keys and the RoPE table stop there");
  for (uint32_t i = 0; i < devices(); ++i)   // no decode step in flight writes the state or the Control
    require(settle(i), "device " + std::to_string(i) + "'s last decode step is still running");
  need_pages(base + uint32_t(ids.size()), "a prompt");   // several requests: the prompt's KV pages first
  if (injected_) require(bool(pf_inject_), "the injected run on prefill needs set_prefill_injector's lists");
  // the prefill's GDN path reads gdn_state directly, so the rows a commit left are replayed into it
  // first; a verify waiting for its commit is dropped (the prompt continues from pos).
  if (spec_on()) {
    flush_gdn();
    q().verify_k = kNoVerify;
  }

  prepare_prefill();
  Qwen4ExpPrefillState& P = *pf_;
  P.walk = wrows;
  // the lent experts' rows back: this prefill overwrites the scratch - a prompt too short for the read ahead (no chunk
  // or pair reaches kPfRingMinRows) not its buffers, whose experts stay lent, nor a narrower walk a wider scratch's
  // tails (Q4LendState::reclaim)
  const bool staged = ids.size() >= kPfRingMinRows;
  for (uint32_t i = 0; i < P.dev.size(); ++i)
    if (Q4LendState* L = P.dev[i]->lend.get()) {
      const uint32_t was = L->level_;
      L->reclaim(staged, wrows);
      if (was != L->level_)   // the level's rows changed (the lent requests' rows stay laid over them)
        for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
          if (r->cpu) r->cpu->set_rows(i, L->rows());
      P.dev[i]->ring->use_level(L->level_);   // its staged rows over the experts this prompt leaves lent
    }
  const uint32_t ndev = devices();
  Qwen4ExpMtpPrefill mp[kPfDepth];   // the head's pass, a slot each (its Control: the slot's)
  if (q().mtp)
    for (uint32_t k = 0; k < kPfDepth; ++k) {
      mp[k].bufs = q().mtp.get();
      mp[k].R = P.dev[ndev - 1]->mtp_R.get();   // one: the passes run in order on the last device's list
      mp[k].embed = q().mtp_bind.embed;
      mp[k].hctl = P.dev[ndev - 1]->hctl->as<Control>() + k;
    }
  const uint64_t tmo = P.timeout_ns;
  const bool inj = injected_;
  if (inj)
    for (uint32_t i = 0; i < ndev; ++i)
      for (auto& m : P.dev[i]->inj)
        if (!m) {
          m = std::make_unique<l0::Mem>(stage_ctx(i), l0::MemKind::Host, pf_injected_bytes(d, model_.pf_rows));
          std::memset(m->ptr(), 0, m->size());
        }
  const auto set_ctl = [&](uint32_t pos, uint32_t n) {
    for (uint32_t i = 0; i < ndev; ++i) {
      stage_control(i)->pos = pos;
      stage_control(i)->n_active = n;
    }
  };

  // prefix cache: with a block hook every chunk ends at a multiple of its stride (prefill_snapshot_point: a 4096-row
  // chunk's points are 4096 apart, no tail rule), at the prompt's last block end below its end, or at the prompt end.
  // The snapshot points: one card each chunk's end before the prompt's; two cards a pair's end where that is a block
  // end before the prompt's, and inside the pair the last block end (where a follow-up turn that leaves the prompt a
  // few ids before its end restarts) and the last chunk start at or below kPrefillTail positions before the end (a
  // turn that rewrites the last tool result). The walk copies the state at each into a host shadow (shadow_copies:
  // after the chunk or pair, or inside the pair before each of the second chunk's layers) and the hooks run from the
  // shadows beside the next chunk or pair, their KV copies on the read ahead's copy-engine list after that walk's
  // expert copies: the devices do not wait for the store. The last pair's hooks run before the head (it writes the
  // Control a hook sets), the hook at the prompt's end after it as before.
  const bool hooked = static_cast<bool>(block_hook_);
  const uint32_t N = base + uint32_t(ids.size());
  const uint32_t last_end = hooked ? (N - 1) / kBlock * kBlock : 0;   // the prompt's last block end below N
  const auto chunk_rows = [&](uint32_t pos) {
    const uint32_t c = prefill_chunk_rows(pos, N - pos, chunk, hooked, kBlock, /*wide_stride=*/true);
    return pos < last_end ? std::min(c, last_end - pos) : c;
  };
  struct Chunk {
    uint32_t pos, C;
  };
  std::vector<Chunk> chunks;
  for (uint32_t pos = base; pos < N; pos += chunks.back().C) chunks.push_back({pos, chunk_rows(pos)});
  const uint32_t n = uint32_t(chunks.size());
  const bool two = ndev == 2;
  uint32_t tail_at = 0;   // the last chunk start at or below N - kPrefillTail (0: none)
  for (uint32_t j = 1; hooked && N > kPrefillTail && j < n && chunks[j].pos <= N - kPrefillTail; ++j)
    tail_at = chunks[j].pos;
  // a unit (one card: a chunk or a pass, below; two cards: pair p) and its snapshot points: the chunk inside it whose
  // start is the point (the unit's chunk count: its end), the shadow it is copied into and the copies.
  // One card: a unit is a chunk, or (no injected rows) two consecutive chunks whose rows fit the walk
  // together - a prompt cut at a snapshot point below a chunk's width (a 4096-id prompt at the block end 2048, a 32k
  // prompt's last 4096 ids at 30720), run as ONE pass of two runs (prefill_pass): every linear and the MoE over both
  // runs' rows at once, each run's own state parts in order, the state at the point between them copied into its
  // shadow before the second run's part of each layer. Each run's rows are what the chunk alone leaves where both are
  // past prefill::kPfSmallMaxRows rows (the GEMM class of the chunk alone and of the pass): only then, so the served
  // outputs are those of the chunks. The 4096-id prompt of a benchy run: 555 ms of walk as two 2048-row chunks, 512 ms
  // as one pass. With the drafter each run taps its own rows (Q4PfRun::taps) and project_unit projects them chunk by
  // chunk, as for a pair.
  const auto joins = [&](uint32_t j) {
    return j + 1 < n && !inj && chunks[j].C + chunks[j + 1].C <= wrows &&
           std::min(chunks[j].C, chunks[j + 1].C) > prefill::kPfSmallMaxRows;
  };
  std::vector<uint32_t> u0;   // each unit's first chunk
  for (uint32_t j = 0; j < n; j += two || joins(j) ? 2 : 1) u0.push_back(j);
  const uint32_t nunit = uint32_t(u0.size());
  const auto unit_n = [&](uint32_t u) { return (u + 1 < nunit ? u0[u + 1] : n) - u0[u]; };
  struct Snap {
    uint32_t at, h;
    uint8_t* sh;
    std::vector<ShadowCopy> sc;
  };
  std::vector<std::vector<Snap>> snaps(nunit);
  for (uint32_t u = 0; hooked && u < nunit; ++u) {
    const uint32_t j0 = u0[u], m = unit_n(u), end = chunks[j0 + m - 1].pos + chunks[j0 + m - 1].C;
    for (uint32_t h = 1; h < m; ++h)   // one card: every chunk end is a snapshot point at a block end
      if (two ? chunks[j0 + h].pos == tail_at || chunks[j0 + h].pos == last_end : chunks[j0 + h].pos % kBlock == 0)
        snaps[u].push_back({chunks[j0 + h].pos, h, nullptr, {}});
    if (end < N && end % kBlock == 0) snaps[u].push_back({end, m, nullptr, {}});
    for (uint32_t k = 0; k < snaps[u].size(); ++k) {   // unit u's at shadows 2 (u % 2) + k: never a pending hook's
      std::unique_ptr<l0::Mem>& b = P.shadow[2 * (u % 2) + k];
      if (!b) b = std::make_unique<l0::Mem>(stage_ctx(0), l0::MemKind::Host, state_bytes());
      snaps[u][k].sh = b->as<uint8_t>();
      snaps[u][k].sc = shadow_copies(snaps[u][k].at);
    }
  }
  const size_t ring_at = state_snapshot_bytes(d, mtp());   // the drafter's ring in a shadow
  // the drafter's taps: the call's last window() positions, each chunk's rows from the window on into the staging (on
  // the last device; device 0's walk writes its taps there over peer access), projected into the ring once every
  // device has finished the chunk - before its hook (save_state reads the ring)
  const uint32_t ws = drafter_ ? uint32_t(std::max<int64_t>(int64_t(base),
                                                           int64_t(base) + int64_t(ids.size()) - drafter_->window()))
                               : 0;
  const size_t tap_row = drafter_ ? drafter_->tap_layers().size() * size_t(d.hidden) * 2 : 0;
  std::vector<Q4PfTaps> ctaps(n), ctaps0(n);   // ctaps0: device 0's (the host route: into the staging's host twin)
  if (drafter_)
    for (uint32_t j = 0; j < n; ++j) {
      const Chunk& c = chunks[j];
      Q4PfTaps& t = ctaps[j];
      t.r0 = ws > c.pos ? std::min(ws - c.pos, c.C) : 0;
      if (t.r0 < c.C) t.dst = df_staging_->as<uint8_t>() + (size_t(c.pos) + t.r0 - ws) * tap_row;
      t.stride = uint32_t(drafter_->tap_layers().size()) * d.hidden;
      t.layers = &drafter_->tap_layers();
      ctaps0[j] = t;
      ctaps0[j].dst = df_stage_for(0, t.dst);
    }
  // chunk j's tapped rows into the drafter's ring: at prefill width in the last device's finished chunk scratch,
  // waited for there (the next chunk's walk reuses the scratch, a hook's snapshot reads the ring); else 8 rows a replay
  const auto project = [&](uint32_t j) {
    const Chunk& c = chunks[j];
    if (!drafter_ || ctaps[j].r0 >= c.C) return;
    const uint32_t at = c.pos + ctaps[j].r0, rows = c.C - ctaps[j].r0;
    Qwen4ExpPrefillState::Dev& D = *P.dev[ndev - 1];
    const auto df = df_use();   // the request's session
    flush_projection();
    const auto t0 = std::chrono::steady_clock::now();
    df_pull(D.cx, ctaps[j].dst, rows);
    if (!q4_project_wide(*drafter_, D.cx, D.kc, D.s, d, max_len_, wrows, ctaps[j].dst, at, rows)) {
      if (df_staging_host_ && !D.cx.wait_for(tmo)) fail("the drafter's tap rows did not cross to the last device");
      drafter_project(ctaps[j].dst, at, rows);
      return;
    }
    if (!D.cx.wait_for(tmo))
      fail("device " + std::to_string(ndev - 1) + "'s drafter projection at " + std::to_string(at) +
           " did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms");
    if (prefill::profile_enabled())   // B70_PREFILL_PROFILE: host-timed, as the replays' line
      std::print(stderr, "drafter projection: {} rows at pos {} at prefill width, {:.2f} ms\n", rows, at,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  };
  bool sent[kPfDepth] = {true, true};   // P4's test hook: whether device 0's half of the slot's pair was appended

  // --n-gram-location ssd: chunk j's PLE q rows read from the drive into slot j % kPleSlots on the PLE layer's device, read
  // ahead - the next chunk's (one card) or the next pair's (two cards) while the device runs the current ones; their
  // slots belong to chunks that have finished there. fill() waits for its chunk's.
  constexpr uint32_t kPleSlots = 2 * kPfDepth;
  const uint32_t pd = model_.placement.device_of(d.ple_layer);
  Q4PleStage* const ple = q().ple.get();
  if (ple && ple_chunks_.empty())
    for (uint32_t k = 0; k < kPleSlots; ++k)
      ple_chunks_.push_back(std::make_unique<l0::Mem>(stage_ctx(pd), l0::MemKind::Host,
                                                      size_t(model_.pf_rows) * Q4PleStage::row_bytes(d)));
  std::vector<uint64_t> ple_ticket(n, 0);
  std::vector<bool> ple_live(n, false);
  const auto ple_issue = [&](uint32_t j) {
    if (!ple || j >= n || ple_ticket[j]) return;
    ple_ticket[j] = ple->chunk(base, ids.data(), chunks[j].pos, chunks[j].C, ple_chunks_[j % kPleSlots]->as<uint8_t>());
    ple_live[j] = true;
  };
  const auto ple_rows = [&](uint32_t j) -> const void* {
    if (!ple) return nullptr;
    ple_issue(j);
    if (ple_live[j]) {
      ple_live[j] = false;
      ple->collect(ple_ticket[j]);
    }
    return ple_chunks_[j % kPleSlots]->ptr();
  };
  const struct PleDrain {   // a prefill that throws: no read still writes into a slot
    Q4PleStage* ple;
    std::vector<uint64_t>& t;
    std::vector<bool>& live;
    ~PleDrain() {
      for (size_t j = 0; ple && j < t.size(); ++j)
        if (live[j]) try {
            ple->collect(t[j]);
          } catch (...) {
          }
    }
  } ple_drain{ple, ple_ticket, ple_live};
  // the first unit's rows (two cards: the first two pairs'); one card issues each next unit's after appending one
  for (uint32_t j = 0; j < (two ? std::min(n, kPleSlots) : unit_n(0)); ++j) ple_issue(j);
  const auto ple_unit = [&](uint32_t u) {   // one card: unit u's rows, into the slots of chunks that have finished
    for (uint32_t h = 0; u < nunit && h < unit_n(u); ++h) ple_issue(u0[u] + h);
  };

  // Chunk j's slot on device i (written while that device's lists are idle): the ids, the device's chunk Control (a
  // copy of its block at pos / C), on the last device the head's, the injected rows of the device's QSA layers.
  const auto fill = [&](uint32_t i, uint32_t j) {
    const Chunk& c = chunks[j];
    const uint32_t k = j % kPfDepth;
    Qwen4ExpPrefillState::Dev& D = *P.dev[i];
    std::memcpy(D.ids_at(k), ids.data() + (c.pos - base), size_t(c.C) * 4);
    *D.ctl_at(k) = *stage_control(i);
    D.ctl_at(k)->pos = c.pos;
    D.ctl_at(k)->n_active = c.C;
    if (q().mtp && i + 1 == ndev) {   // the head's pass covers positions pos - 1 .. pos + C - 2 (from 0 at pos 0)
      Control* h = D.hctl->as<Control>() + k;
      *h = *hctl();
      h->pos = c.pos == 0 ? 0 : c.pos - 1;
      h->n_active = mtp_prefill_rows(c.pos, c.C);
    }
    if (inj) {   // the caller's lists for this chunk, of each QSA layer this device holds
      for (uint32_t l = 0; l < d.layers; ++l) {
        if (!d.is_qsa(l) || model_.placement.device_of(l) != i) continue;
        const uint32_t qi = d.qsa_before(l);
        pf_inject_(qi, c.pos, c.C,
                   reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(D.inj[k]->ptr()) + pf_list_at(qi, wrows)));
      }
    }
  };
  // One card: unit u appended (its lists idle) - chunk j0's walk, or the pair's pass - and the state at its snapshot
  // points into their shadows.
  const auto run_unit = [&](uint32_t u) {
    Qwen4ExpPrefillState::Dev& D = *P.dev[0];
    const uint32_t j0 = u0[u], m = unit_n(u), k0 = j0 % kPfDepth;
    const bool head = q().mtp != nullptr;
    for (uint32_t h = 0; h < m; ++h) fill(0, j0 + h);
    if (D.ring) D.ring->reset();   // the device's lists are idle: its previous unit has finished
    const Q4PfRing ring = D.ring ? D.ring->view(true, true) : Q4PfRing{};
    if (m == 1) {
      const bool staged = D.ring && pf_ring_staged(chunks[j0].C, 0);   // a short chunk reads its experts in place
      runtime::qwen4exp::prefill_chunk(D.cx, D.kc, D.s, model_, model_.parts[0], stage_buffers(0), chunks[j0].pos,
                                       chunks[j0].C, inj ? D.inj[k0].get() : nullptr, false, head ? &mp[k0] : nullptr,
                                       D.ctl_at(k0), D.ids_at(k0), staged ? &ring : nullptr,
                                       drafter_ ? &ctaps[j0] : nullptr, pd == 0 ? ple_rows(j0) : nullptr, wrows);
    } else {
      // the runs' ids back to back in the first chunk's slot; each run its chunk's Controls and PLE rows
      std::array<Q4PfRun, 2> pr{};
      uint32_t row0 = 0;
      // --n-gram-location ssd: rows still being read - the pass is appended at once and waits on the device for
      // q().ple_ready before the PLE layer, which the host signals once they have landed: the reads overlap the
      // host's appends, the embedding and layer 0 (a 4,096-id prompt's rows read from the drive: its pass ~12 ms sooner)
      const bool gate = ple && pd == 0 && (ple_live[j0] || ple_live[j0 + 1]);
      if (gate) q().ple_ready->host_reset();
      for (uint32_t h = 0; h < m; ++h) {
        const uint32_t j = j0 + h, k = j % kPfDepth;
        if (h) std::memcpy(D.ids_at(k0) + row0, D.ids_at(k), size_t(chunks[j].C) * 4);
        ple_issue(j);
        pr[h] = {row0, chunks[j].pos, chunks[j].C, &stage_buffers(0), D.ctl_at(k), D.ids_at(k0) + row0,
                 ple ? ple_chunks_[j % kPleSlots]->ptr() : nullptr, head ? &mp[k] : nullptr,
                 drafter_ ? &ctaps[j] : nullptr};
        row0 += chunks[j].C;
      }
      if (!P.pass_ctl[0])
        P.pass_ctl[0] = std::make_unique<l0::Mem>(stage_ctx(0), l0::MemKind::Host,
                                                  (kPfDepth + 2 * (size_t(seqs()) + 1)) * sizeof(Control));
      Control* const pc = P.pass_ctl[0]->as<Control>();   // the pass's: the first run's at the pass's rows
      *pc = *D.ctl_at(k0);
      pc->n_active = row0;
      const auto before = [&](uint32_t h, uint32_t l, bool at_ple) {
        if (gate && at_ple && h == 0) D.cx.wait_event(q().ple_ready->handle());
        for (const Snap& sn : snaps[u])
          if (sn.h == h)
            for (const ShadowCopy& c : sn.sc)
              if (c.layer == l && c.ple == at_ple) D.cx.copy(sn.sh + c.at, c.dev, c.bytes);
      };
      const bool staged = D.ring && pf_ring_staged(row0, 0);
      runtime::qwen4exp::prefill_pass(D.cx, D.kc, D.s, model_, model_.parts[0], pc, std::span(pr.data(), m),
                                      staged ? &ring : nullptr, wrows,
                                      snaps[u].empty() && !gate ? std::function<void(uint32_t, uint32_t, bool)>() : before);
      if (gate) {   // released also when a read failed: the pass drains on the slot's rows, then the error is thrown
        std::exception_ptr err;
        for (uint32_t h = 0; h < m; ++h) try {
            ple_rows(j0 + h);
          } catch (...) {
            if (!err) err = std::current_exception();
          }
        q().ple_ready->host_signal();
        if (err) {
          D.cx.wait_for(tmo);
          std::rethrow_exception(err);
        }
      }
    }
    for (const Snap& sn : snaps[u])   // its end's state into the shadow
      if (sn.h == m)
        for (const ShadowCopy& c : sn.sc) D.cx.copy(sn.sh + c.at, c.dev, c.bytes);
  };
  // Two cards: pair p is chunks 2p and 2p + 1 (the prompt's last pair may be one chunk), at slots 0 and 1.
  const uint32_t npair = (n + 1) / 2;
  const auto pair_n = [&](uint32_t p) { return std::min(2u, n - 2 * p); };
  // Chunk h of pair p's residual rows on device D: the pair's first chunk's own, else the scratch's.
  const auto rows_H = [&](Qwen4ExpPrefillState::Dev& D, uint32_t p, uint32_t h) {
    return pair_n(p) == 2 && h == 0 ? D.H1->ptr() : D.s.H.ptr();
  };
  // Device i's half of pair p (its lists idle): its slots, then both chunks a layer at a time; the state at the pair's
  // snapshot points into their shadows (inside the pair before the second chunk's layers, then the pair's end).
  const auto walk = [&](uint32_t i, uint32_t p) {
    Qwen4ExpPrefillState::Dev& D = *P.dev[i];
    const uint32_t m = pair_n(p), j0 = 2 * p;
    for (uint32_t h = 0; h < m; ++h) fill(i, j0 + h);
    if (D.ring) D.ring->reset();
    const bool staged = D.ring && pf_ring_staged(chunks[j0].C, m == 2 ? chunks[j0 + 1].C : 0);
    const bool head = q().mtp && i + 1 == ndev;
    std::array<Q4PfRing, 2> rv{};
    std::array<Q4PfChunk, 2> c{};
    for (uint32_t h = 0; h < m; ++h) {   // chunk j0 + h's slot is h (j0 is even)
      const Chunk& ch = chunks[j0 + h];
      if (staged) rv[h] = D.ring->view(h == 0, h + 1 == m);
      c[h] = {ch.pos, ch.C, inj ? D.inj[h].get() : nullptr, head ? &mp[h] : nullptr, D.ctl_at(h), D.ids_at(h),
              staged ? &rv[h] : nullptr, m == 2 && h == 0 ? &D.own : nullptr,
              drafter_ ? &(i == 0 ? ctaps0 : ctaps)[j0 + h] : nullptr,
              i == pd ? ple_rows(j0 + h) : nullptr, wrows};
    }
    const auto before = [&](uint32_t h, uint32_t l) {
      for (const Snap& sn : snaps[p])
        if (sn.h == h)
          for (const ShadowCopy& k : sn.sc)
            if (k.device == i && k.layer == l) D.cx.copy(sn.sh + k.at, k.dev, k.bytes);
    };
    const bool inside = !snaps[p].empty() && snaps[p].front().h < m;
    prefill_pair_pp(D.cx, D.kc, D.s, model_, model_.parts[i], stage_buffers(i), two, c, m,
                    inside ? std::function<void(uint32_t, uint32_t)>(before) : nullptr);
    if (!snaps[p].empty() && snaps[p].back().h == m)
      for (const ShadowCopy& k : snaps[p].back().sc)
        if (k.device == i) D.cx.copy(snaps[p].back().sh + k.at, k.dev, k.bytes);
  };
  const size_t rows_max = size_t(model_.pf_rows) * d.hc_n() * 2;
  // The prefill landing buffer holds a chunk's H rows (and no norm sums).
  contract_assert(!two || (rows_max <= P.link[0]->layout.resid_bytes && P.link[0]->layout.sumsq_bytes == 0));
  // Device 0's walk of pair p.
  const auto run0 = [&](uint32_t p) {
    const uint32_t k = p % kPfDepth;
    // P4's test hook (drop_next_handoff, decode's): device 0's half of this pair is not appended - a hand-off that
    // never arrives.
    sent[k] = !drop_next_;
    drop_next_ = false;
    if (!sent[k]) return;
    walk(0, p);
  };
  // Device 0's hand-off of pair p after its walk - appended once device 1 has finished pair p - 1 (whose copies out
  // of the landing buffers it overwrites): each chunk's H into landing slot h, its event.
  const auto send0 = [&](uint32_t p) {
    for (uint32_t h = 0; h < pair_n(p); ++h) P.link[h]->event->host_reset();
    if (!sent[p % kPfDepth]) return;
    Qwen4ExpPrefillState::Dev& D0 = *P.dev[0];
    for (uint32_t h = 0; h < pair_n(p); ++h) {
      PipelineLink& L = *P.link[h];
      D0.cx.copy(L.landing.as<uint8_t>(), rows_H(D0, p, h), size_t(chunks[2 * p + h].C) * d.hc_n() * 2);
      D0.cx.signal(L.event->handle());
    }
  };
  const auto run1 = [&](uint32_t p) {
    Qwen4ExpPrefillState::Dev& D1 = *P.dev[1];
    for (uint32_t h = 0; h < pair_n(p); ++h) {
      PipelineLink& L = *P.link[h];
      D1.cx.wait_event(L.event->handle());
      D1.cx.copy(rows_H(D1, p, h), L.landing.as<uint8_t>(), size_t(chunks[2 * p + h].C) * d.hc_n() * 2);
    }
    walk(1, p);
  };
  // One card: chunk j; two cards: pair j.
  const auto wait0 = [&](uint32_t j) {
    if (!P.dev[0]->cx.wait_for(tmo))
      fail("device 0's prefill chunk at " + std::to_string(chunks[u0[j]].pos) + " did not finish within " +
           std::to_string(opt_.prefill_timeout_ms) + " ms");
  };
  const auto wait1 = [&](uint32_t p) {
    Qwen4ExpPrefillState::Dev& D0 = *P.dev[0];
    Qwen4ExpPrefillState::Dev& D1 = *P.dev[1];
    if (D1.cx.wait_for(tmo)) return;
    // Device 1 still waits (on the event device 0 never signalled, or on a hung walk): release it so its list drains
    // on garbage instead of holding the device, then report.
    P.signal_links();
    const bool drained = D1.cx.wait_for(tmo);
    const bool d0 = D0.cx.wait_for(tmo);
    const Chunk& c = chunks[2 * p];
    uint32_t rows = 0;
    for (uint32_t h = 0; h < pair_n(p); ++h) rows += chunks[2 * p + h].C;
    fail("device 1's prefill chunks at " + std::to_string(c.pos) + " (" + std::to_string(rows) +
         " rows) did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms - " +
         (d0 ? "device 0 finished but its rows never released device 1" : "device 0 did not finish either") +
         " (the prefill link's cross-device event; device 1 " + (drained ? "released" : "did not drain") + ")" +
         (sent[p % kPfDepth] ? "" : " [device 0's half was not appended: drop_next_handoff()]"));
  };
  // The unit's chunks' tapped rows into the drafter's ring, and the ring at each of its snapshot points into the
  // point's shadow (after the chunks before it).
  const auto project_unit = [&](uint32_t u) {
    const uint32_t j0 = u0[u], m = unit_n(u);
    for (uint32_t h = 1; h <= m; ++h) {
      project(j0 + h - 1);
      for (const Snap& sn : snaps[u])
        if (sn.h == h && drafter_) {
          const auto df = df_use();
          flush_projection();
          drafter_->save_ring(stage_imm(ndev - 1), sn.sh + ring_at);
        }
    }
  };
  // The unit's snapshot points whose hooks have not run: each with the state at exactly [0, at) - so said in every
  // Control first - from its shadow while the devices run the next unit, save_kv's copies on the read ahead's lists. A
  // hook that throws leaves the devices past its point: the lists drain and the engine is broken (reset() first).
  std::vector<std::pair<uint32_t, const uint8_t*>> hooks;
  bool kv_queued = false;   // a hook's KV copies on the read ahead's lists
  const auto run_hooks = [&] {
    for (const auto& [at, sh] : std::exchange(hooks, {})) {
      set_ctl(at, 0);
      pf_shadow_ = sh;
      for (auto& D : P.dev)
        if (D->ring) pf_kv_.push_back(D->ring->list);
      if (pf_kv_.size() != ndev) pf_kv_.clear();
      kv_queued = kv_queued || !pf_kv_.empty();
      try {
        block_hook_(at, true);
      } catch (...) {
        pf_shadow_ = nullptr;
        pf_kv_.clear();
        if (two) P.signal_links();
        for (auto& D : P.dev) {
          D->cx.wait_for(tmo);
          if (D->ring) zeCommandListHostSynchronize(D->ring->list, tmo);
        }
        q().broken = true;
        throw;
      }
      pf_shadow_ = nullptr;
      pf_kv_.clear();
    }
  };
  const auto queue_hooks = [&](uint32_t u) {
    for (const Snap& sn : snaps[u]) hooks.emplace_back(sn.at, sn.sh);
  };

  if (!two) {
    run_unit(0);
    ple_unit(1);
    for (uint32_t u = 0; u < nunit; ++u) {
      wait0(u);
      project_unit(u);
      queue_hooks(u);
      if (u + 1 < nunit) {
        run_unit(u + 1);
        ple_unit(u + 2);
        run_hooks();   // unit u's, beside unit u + 1
      }
    }
    run_hooks();   // a last pass's point between its runs, before the head
  } else {
    for (uint32_t p = 0; p < npair; ++p) {
      if (p >= 1) wait0(p - 1);
      run0(p);
      ple_issue(2 * p + 2);   // the next pair's, into pair p - 1's slots (finished on device 0)
      ple_issue(2 * p + 3);
      if (p >= 1) {
        wait1(p - 1);
        project_unit(p - 1);
        queue_hooks(p - 1);
      }
      send0(p);
      run1(p);
      run_hooks();   // pair p - 1's, beside pair p
    }
    wait1(npair - 1);
    wait0(npair - 1);
    project_unit(npair - 1);
    queue_hooks(npair - 1);
    run_hooks();   // the last pair's, before the head
  }
  P.last = (n - 1) % kPfDepth;
  if (ple) ple->note(base, ids.data(), uint32_t(ids.size()));
  const uint32_t C = chunks[n - 1].C;
  uint32_t last_row = C - 1;   // in the scratch's rows: the last chunk's from row 0, a last pass's runs back to back
  for (uint32_t j = u0[nunit - 1]; !two && j + 1 < n; ++j) last_row += chunks[j].C;
  if (q().mtp) {   // the head's Control as the sequential form left it: the last chunk's
    const Control& h = *(P.dev[ndev - 1]->hctl->as<Control>() + P.last);
    hctl()->pos = h.pos;
    hctl()->n_active = h.n_active;
  }

  // The tail on the last device: pos = base + L - 1 and n_active = 1 make argmax_stage2 leave pos = base + L and the
  // first generated id in cur_token[0]; `last_row` is the last chunk's last row.
  set_ctl(base + uint32_t(ids.size()) - 1, 1);
  {
    Qwen4ExpPrefillState::Dev& D = *P.dev[ndev - 1];
    const void* R_last = q().mtp ? static_cast<const uint8_t*>(mp[0].R->ptr()) + size_t(C) * d.hc_n() * 2 : nullptr;
    // the head reads and writes the device's Control (device memory): the host's in, then its pos and id back
    Qwen4ExpBuffers& hb = stage_buffers(ndev - 1);
    stage_imm(ndev - 1).copy(hb.control.ptr(), stage_control(ndev - 1), sizeof(Control));
    runtime::qwen4exp::prefill_head(D.cx, D.kc, D.s, model_, model_.parts[ndev - 1], hb, last_row, R_last);
    if (!D.cx.wait_for(tmo))
      fail("device " + std::to_string(ndev - 1) + "'s prefill head did not finish within " +
           std::to_string(opt_.prefill_timeout_ms) + " ms");
    stage_imm(ndev - 1).copy(stage_control(ndev - 1), hb.control.ptr(), sizeof(Control));
  }
  if (kv_queued)   // the hooks' KV copies behind the read ahead's
    for (auto& D : P.dev)
      if (zeCommandListHostSynchronize(D->ring->list, tmo) != ZE_RESULT_SUCCESS)
        fail("a block hook's KV copies did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms");
  // The token's way back (the pipeline-parallel mirror): device 0 reads pos and cur_token from its own block next step.
  if (ndev == 2) std::memcpy(stage_control(0), stage_control(1), sizeof(Control));
  if (hooked) {   // the prompt end, the first generated id in cur_token
    const uint32_t end = base + uint32_t(ids.size());
    block_hook_(end, end % kBlock == 0);
  }
  for (auto& D : P.dev)   // the scratch is idle until the next prefill: lend it to the tier
    if (D->lend) D->lend->fill();
}


void Qwen4ExpEngine::prefill_runs(std::span<const PrefillRunIn> runs) {
  const model::Qwen4ExpDesc& d = model_.desc;
  require(!injected_ && !block_hook_, "a pass runs without an injected selection or a block hook");
  require(!runs.empty() && runs.size() <= seqs(), "a pass of " + std::to_string(runs.size()) + " runs");
  require(pass_heads_.empty(), "the last pass's heads have not all run (prefill_head)");
  // each run's calls act on its request: bound on this thread for the call, as bind() binds a request's own thread
  const struct Bound {
    uint64_t serial;
    uint32_t seq;
    ~Bound() {
      bound_serial_ = serial;
      bound_seq_ = seq;
    }
  } was{bound_serial_, bound_seq_};
  const auto use = [&](uint32_t slot) {
    bound_serial_ = serial_;
    bound_seq_ = slot;
  };
  const uint32_t ndev = devices(), cap = model_.pf_rows, K = uint32_t(runs.size());
  uint32_t total = 0;
  for (uint32_t i = 0; i < K; ++i) {
    require(runs[i].slot < seqs() && runs[i].n > 0 && runs[i].ids, "a run's slot or ids");
    for (uint32_t k = 0; k < i; ++k) require(runs[k].slot != runs[i].slot, "a slot twice in one pass");
    total += runs[i].n;
  }
  require(total <= ndev * cap, "a call of " + std::to_string(total) + " rows exceeds " + std::to_string(ndev) +
                                   " pass(es) of the prefill scratch's " + std::to_string(cap));
  if (ndev == 2 && K == 1) {   // one run on two cards: prefill() of its ids (its pair, its head with it)
    use(runs[0].slot);
    prefill(std::vector<uint32_t>(runs[0].ids, runs[0].ids + runs[0].n));
    if (runs[0].last) pass_heads_.push_back({runs[0].slot, kHeadRan, 0, false});
    return;
  }
  for (const PrefillRunIn& r : runs) {
    use(r.slot);
    claim();
    q().rows_at = kNoRows;
  }
  const std::unique_lock alone(run_mu_);
  prefilling_ = this;
  const struct Done {
    ~Done() { prefilling_ = nullptr; }
  } done;
  std::vector<uint32_t> base(K);
  for (uint32_t i = 0; i < K; ++i) {
    const PrefillRunIn& r = runs[i];
    use(r.slot);
    if (q().broken) throw std::runtime_error("pipeline: a hand-off failed earlier in this session; reset() first");
    for (uint32_t k = 0; k < r.n; ++k)
      require(r.ids[k] < d.vocab, "id " + std::to_string(r.ids[k]) + " is outside the vocabulary (" +
                                      std::to_string(d.vocab) + " rows)");
    base[i] = stage_control(ndev - 1)->pos;
    require(size_t(base[i]) + r.n <= max_len_, "pos " + std::to_string(base[i]) + " + " + std::to_string(r.n) +
                                                    " ids exceeds max_len " + std::to_string(max_len_));
    for (uint32_t dev = 0; dev < ndev; ++dev)
      require(settle(dev), "request " + std::to_string(r.slot) + "'s last decode step is still running");
    need_pages(base[i] + r.n, "a prompt");
    if (spec_on()) {
      flush_gdn();
      q().verify_k = kNoVerify;
    }
  }
  // The passes: one card one; two cards (pp) fill the first in order (the run that does not fit leads the second with
  // its rest), then the second - walked as a pair, as prefill() walks a prompt's two chunks.
  struct Part {
    uint32_t k, pos, rows, row0;
  };
  std::array<std::vector<Part>, kPfDepth> parts;
  uint32_t fill[kPfDepth] = {0, 0};
  for (uint32_t k = 0; k < K; ++k) {
    uint32_t pos = base[k], left = runs[k].n;
    const uint32_t a = std::min(left, cap - fill[0]);
    if (a != 0) {
      parts[0].push_back({k, pos, a, fill[0]});
      fill[0] += a;
      pos += a;
      left -= a;
    }
    if (left != 0) {
      parts[1].push_back({k, pos, left, fill[1]});
      fill[1] += left;
    }
  }
  const uint32_t npass = parts[1].empty() ? 1 : 2;
  const uint32_t wmax = std::max(fill[0], fill[1]);
  const uint32_t wrows = wmax <= kPfC ? kPfC : wmax <= kPfCWide ? std::min(cap, kPfCWide) : cap;
  prepare_prefill();
  Qwen4ExpPrefillState& P = *pf_;
  P.walk = wrows;
  const uint64_t tmo = P.timeout_ns;
  const bool staged = total >= kPfRingMinRows;
  for (uint32_t i = 0; i < ndev; ++i)
    if (Q4LendState* L = P.dev[i]->lend.get()) {
      const uint32_t lv = L->level_;
      L->reclaim(staged, wrows);
      if (lv != L->level_)
        for (const std::unique_ptr<Seq>& r : seqs_)
          if (r->cpu) r->cpu->set_rows(i, L->rows());
      P.dev[i]->ring->use_level(L->level_);
    }
  // each device's Controls (host, lazy): a pass's, then a part's and its head's a part (at most a run a request and
  // one split run)
  const size_t nctl = kPfDepth + 2 * (size_t(seqs()) + 1);
  for (uint32_t i = 0; i < ndev; ++i)
    if (!P.pass_ctl[i]) P.pass_ctl[i] = std::make_unique<l0::Mem>(stage_ctx(i), l0::MemKind::Host, nctl * sizeof(Control));
  const auto part_ctl = [&](uint32_t i, uint32_t j) { return P.pass_ctl[i]->as<Control>() + kPfDepth + 2 * j; };
  // --n-gram-location ssd: each part's n-gram rows at its rows of its pass's staging slot on the PLE layer's device
  const uint32_t pd = model_.placement.device_of(d.ple_layer);
  const bool ple_ssd = q().ple != nullptr;
  if (ple_ssd && ple_chunks_.empty())
    for (uint32_t k = 0; k < 2 * kPfDepth; ++k)
      ple_chunks_.push_back(std::make_unique<l0::Mem>(stage_ctx(pd), l0::MemKind::Host,
                                                      size_t(model_.pf_rows) * Q4PleStage::row_bytes(d)));
  // the drafter: each run's rows inside its window of its end (the positions its ring reads back), staged run after
  // run on the last device (device 0's walk writes its taps there over peer access)
  std::vector<uint32_t> df_from(K, 0), stage0(K, 0);
  const size_t tap_row = drafter_ ? drafter_->tap_layers().size() * size_t(d.hidden) * 2 : 0;
  if (drafter_) {
    const uint64_t w = drafter_->window();
    uint32_t at = 0;
    for (uint32_t k = 0; k < K; ++k) {
      const uint64_t end = uint64_t(base[k]) + runs[k].n;
      df_from[k] = uint32_t(end > w ? std::max<uint64_t>(base[k], end - w) : base[k]);
      stage0[k] = at;
      at += uint32_t(end - df_from[k]);
    }
    require(size_t(at) + 256 <= df_staging_->size() / tap_row,
            "the runs' tapped rows (" + std::to_string(at) + ") exceed the drafter's staging");
  }
  // every part's Controls, ids, n-gram rows and taps; on each device its runs of each pass
  std::vector<Part> all;
  for (uint32_t h = 0; h < npass; ++h) all.insert(all.end(), parts[h].begin(), parts[h].end());
  std::vector<Qwen4ExpMtpPrefill> mp(all.size());
  std::vector<Q4PfTaps> taps(all.size()), taps0(all.size());   // taps0: device 0's on the host route
  std::array<std::array<std::vector<Q4PfRun>, kPfDepth>, 2> pr;
  for (uint32_t h = 0, j = 0; h < npass; ++h) {
    if (ple_ssd) {
      uint8_t* dst = ple_chunks_[h]->as<uint8_t>();
      for (const Part& t : parts[h]) {
        use(runs[t.k].slot);
        q().ple->collect(q().ple->chunk(base[t.k], runs[t.k].ids, t.pos, t.rows,
                                        dst + size_t(t.row0) * Q4PleStage::row_bytes(d)));
      }
    }
    for (const Part& t : parts[h]) {
      const PrefillRunIn& r = runs[t.k];
      use(r.slot);
      Q4PfTaps* tp = nullptr;
      if (drafter_ && t.pos + t.rows > df_from[t.k]) {
        Q4PfTaps& x = taps[j];
        x.r0 = df_from[t.k] > t.pos ? df_from[t.k] - t.pos : 0;
        x.dst = df_staging_->as<uint8_t>() + (size_t(stage0[t.k]) + t.pos + x.r0 - df_from[t.k]) * tap_row;
        x.stride = uint32_t(drafter_->tap_layers().size()) * d.hidden;
        x.layers = &drafter_->tap_layers();
        tp = &x;
        taps0[j] = x;
        taps0[j].dst = df_stage_for(0, x.dst);
      }
      if (q().mtp) {   // the head's pass covers positions pos - 1 .. pos + rows - 2 (from 0 at pos 0)
        Control* hc = part_ctl(ndev - 1, j) + 1;
        *hc = *hctl();
        hc->pos = t.pos == 0 ? 0 : t.pos - 1;
        hc->n_active = mtp_prefill_rows(t.pos, t.rows);
        mp[j].bufs = q().mtp.get();
        mp[j].R = P.dev[ndev - 1]->mtp_R.get();
        mp[j].embed = q().mtp_bind.embed;
        mp[j].hctl = hc;
      }
      for (uint32_t i = 0; i < ndev; ++i) {
        Qwen4ExpPrefillState::Dev& D = *P.dev[i];
        std::memcpy(D.ids_at(h) + t.row0, r.ids + (t.pos - base[t.k]), size_t(t.rows) * 4);
        Control* c = part_ctl(i, j);
        *c = *stage_control(i);
        c->pos = t.pos;
        c->n_active = t.rows;
        pr[i][h].push_back({t.row0, t.pos, t.rows, &stage_buffers(i), c, D.ids_at(h) + t.row0,
                            ple_ssd && i == pd ? ple_chunks_[h]->as<uint8_t>() + size_t(t.row0) * Q4PleStage::row_bytes(d)
                                               : nullptr,
                            q().mtp && i + 1 == ndev ? &mp[j] : nullptr, tp && i == 0 ? &taps0[j] : tp});
      }
      ++j;
    }
    for (uint32_t i = 0; i < ndev; ++i) {   // the pass's Control: its first part's at the pass's rows
      Control* pc = P.pass_ctl[i]->as<Control>() + h;
      *pc = *pr[i][h][0].ctl;
      pc->n_active = fill[h];
    }
  }
  if (ndev == 1) {
    Qwen4ExpPrefillState::Dev& D = *P.dev[0];
    if (D.ring) D.ring->reset();
    const Q4PfRing ring = D.ring ? D.ring->view(true, true) : Q4PfRing{};
    const bool rs = D.ring && pf_ring_staged(total, 0);
    prefill_pass(D.cx, D.kc, D.s, model_, model_.parts[0], P.pass_ctl[0]->as<Control>(), pr[0][0], rs ? &ring : nullptr,
                 wrows);
    if (!D.cx.wait_for(tmo))
      fail("the prefill pass of " + std::to_string(K) + " runs (" + std::to_string(total) +
           " rows) did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms");
  } else {
    // pp: each device walks the passes as a pair (the first keeps its own residual rows, inject weights and MoE
    // output), device 0's rows crossing a pass a landing slot, device 1's list waiting on each crossing's event
    const auto rows_H = [&](Qwen4ExpPrefillState::Dev& D, uint32_t h) {
      return npass == 2 && h == 0 ? D.H1->ptr() : D.s.H.ptr();
    };
    const auto walk = [&](uint32_t i) {
      Qwen4ExpPrefillState::Dev& D = *P.dev[i];
      if (D.ring) D.ring->reset();
      const bool rs = D.ring && pf_ring_staged(fill[0], npass == 2 ? fill[1] : 0);
      std::array<Q4PfRing, 2> rv{};
      std::array<Q4PfChunk, 2> c{};
      for (uint32_t h = 0; h < npass; ++h) {
        if (rs) rv[h] = D.ring->view(h == 0, h + 1 == npass);
        const Q4PfRun& r0 = pr[i][h][0];
        c[h].pos = r0.pos;
        c[h].C = fill[h];
        c[h].mtp = r0.mtp;
        c[h].ctl = P.pass_ctl[i]->as<Control>() + h;
        c[h].ids = D.ids_at(h);
        c[h].ring = rs ? &rv[h] : nullptr;
        c[h].own = npass == 2 && h == 0 ? &D.own : nullptr;
        c[h].ple_stage = r0.ple_stage;
        c[h].rows = wrows;
        c[h].runs = pr[i][h];
      }
      prefill_pair_pp(D.cx, D.kc, D.s, model_, model_.parts[i], stage_buffers(i), true, c, npass);
    };
    Qwen4ExpPrefillState::Dev& D0 = *P.dev[0];
    Qwen4ExpPrefillState::Dev& D1 = *P.dev[1];
    walk(0);
    for (uint32_t h = 0; h < npass; ++h) {
      PipelineLink& L = *P.link[h];
      L.event->host_reset();
      D0.cx.copy(L.landing.as<uint8_t>(), rows_H(D0, h), size_t(fill[h]) * d.hc_n() * 2);
      D0.cx.signal(L.event->handle());
    }
    for (uint32_t h = 0; h < npass; ++h) {
      PipelineLink& L = *P.link[h];
      D1.cx.wait_event(L.event->handle());
      D1.cx.copy(rows_H(D1, h), L.landing.as<uint8_t>(), size_t(fill[h]) * d.hc_n() * 2);
    }
    walk(1);
    if (!D1.cx.wait_for(tmo)) {
      P.signal_links();
      D1.cx.wait_for(tmo);
      const bool d0 = D0.cx.wait_for(tmo);
      fail("device 1's prefill pass of " + std::to_string(K) + " runs (" + std::to_string(total) +
           " rows) did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms - " +
           (d0 ? "device 0 finished but its rows never released device 1" : "device 0 did not finish either"));
    }
    if (!D0.cx.wait_for(tmo))
      fail("device 0's prefill pass did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms");
  }
  P.last = 0;
  // each run's tapped rows into its drafter session's ring: at prefill width in the last device's finished pass scratch
  // (the rows the heads read are not touched), else 8 rows a replay
  if (drafter_) {
    Qwen4ExpPrefillState::Dev& D = *P.dev[ndev - 1];
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t end = base[k] + runs[k].n;
      if (end <= df_from[k]) continue;
      use(runs[k].slot);
      const auto df = df_use();
      flush_projection();
      const uint8_t* staging = df_staging_->as<uint8_t>() + size_t(stage0[k]) * tap_row;
      df_pull(D.cx, staging, end - df_from[k]);
      if (!q4_project_wide(*drafter_, D.cx, D.kc, D.s, d, max_len_, wrows, staging, df_from[k], end - df_from[k])) {
        if (df_staging_host_ && !D.cx.wait_for(tmo)) fail("the drafter's tap rows did not cross to the last device");
        drafter_project(staging, df_from[k], end - df_from[k]);
        continue;
      }
      if (!D.cx.wait_for(tmo))
        fail("device " + std::to_string(ndev - 1) + "'s drafter projection at " + std::to_string(df_from[k]) +
             " did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms");
    }
  }
  // where each run's last part is: its pass and its last row there
  std::vector<std::pair<uint32_t, uint32_t>> last_at(K);
  for (uint32_t h = 0; h < npass; ++h)
    for (const Part& t : parts[h]) last_at[t.k] = {h, t.row0 + t.rows - 1};
  for (uint32_t j = 0; j < all.size(); ++j) {   // the head's Control as the run's last part left it
    if (!q().mtp) break;
    use(runs[all[j].k].slot);
    hctl()->pos = mp[j].hctl->pos;
    hctl()->n_active = mp[j].hctl->n_active;
  }
  for (uint32_t k = 0; k < K; ++k) {
    const PrefillRunIn& r = runs[k];
    use(r.slot);
    if (q().ple) q().ple->note(base[k], r.ids, r.n);
    if (r.last) {
      pass_heads_.push_back({r.slot, last_at[k].second, base[k] + r.n, npass == 2 && last_at[k].first == 0});
    } else {
      for (uint32_t i = 0; i < ndev; ++i) stage_control(i)->pos = base[k] + r.n;
    }
  }
  if (pass_heads_.empty())   // no head reads the scratch: lend it to the tier
    for (auto& D : P.dev)
      if (D->lend) D->lend->fill();
}

void Qwen4ExpEngine::prefill_head(uint32_t slot) {
  const auto it = std::find_if(pass_heads_.begin(), pass_heads_.end(), [&](const PassHead& h) { return h.slot == slot; });
  require(it != pass_heads_.end(), "slot " + std::to_string(slot) + " has no ending run in the last pass");
  const PassHead h = *it;
  pass_heads_.erase(it);
  if (h.row == kHeadRan) return;   // prefill() ran it
  const struct Bound {
    uint64_t serial;
    uint32_t seq;
    ~Bound() {
      bound_serial_ = serial;
      bound_seq_ = seq;
    }
  } was{bound_serial_, bound_seq_};
  bound_serial_ = serial_;
  bound_seq_ = slot;
  const std::unique_lock alone(run_mu_);
  Qwen4ExpPrefillState& P = *pf_;
  const uint32_t last = devices() - 1;
  Qwen4ExpPrefillState::Dev& D = *P.dev[last];
  stage_control(last)->pos = h.end - 1;
  stage_control(last)->n_active = 1;
  // with the MTP head its pass left the run's last R row in the head's hh row 0
  const void* R_last = q().mtp ? q().mtp->hh_row(0) : nullptr;
  Qwen4ExpBuffers& hb = stage_buffers(last);
  stage_imm(last).copy(hb.control.ptr(), stage_control(last), sizeof(Control));
  runtime::qwen4exp::prefill_head(D.cx, D.kc, D.s, model_, model_.parts[last], hb, h.row, R_last,
                                  h.own ? &D.own : nullptr);
  if (!D.cx.wait_for(P.timeout_ns))
    fail("request " + std::to_string(slot) + "'s prefill head did not finish within " +
         std::to_string(opt_.prefill_timeout_ms) + " ms");
  stage_imm(last).copy(stage_control(last), hb.control.ptr(), sizeof(Control));
  if (last == 1) std::memcpy(stage_control(0), stage_control(1), sizeof(Control));   // the token's way back
  if (pass_heads_.empty())
    for (auto& d : P.dev)
      if (d->lend) d->lend->fill();
}

// --- the host route's prompt taps (PipelineOptions::host_landing, two cards) ------------------------------------

void* Qwen4ExpEngine::df_stage_for(uint32_t dev, void* staging) const {
  if (dev != 0 || !df_staging_host_ || !staging) return staging;
  return df_staging_host_->as<uint8_t>() + (static_cast<uint8_t*>(staging) - df_staging_->as<uint8_t>());
}

void Qwen4ExpEngine::df_pull(prefill::Context& cx, const void* staging, uint32_t rows) const {
  if (!df_staging_host_ || rows == 0) return;
  const model::Qwen4ExpDesc& d = model_.desc;
  const std::vector<uint32_t>& t = drafter_->tap_layers();
  // device 0's taps: layer l's where device 0 holds the layer whose walk takes it (l + 1 where it is read at the next
  // layer's input) - the first n0 of the ascending tapped layers
  const uint32_t read = kernels::qwen4exp::taps_at_read(kernels::qwen4exp::shapes(d)) ? 1 : 0;
  const uint32_t first1 = model_.parts[1].first;
  const size_t n0 = size_t(std::count_if(t.begin(), t.end(), [&](uint32_t l) { return l + read < first1; }));
  if (n0 == 0) return;
  const size_t slot = size_t(d.hidden) * 2, row = t.size() * slot;
  const size_t at = static_cast<const uint8_t*>(staging) - df_staging_->as<uint8_t>();
  cx.copy_2d(df_staging_->as<uint8_t>() + at, row, df_staging_host_->as<uint8_t>() + at, row, n0 * slot, rows);
}

}  // namespace runtime::qwen4exp
