#include "runtime/pipeline_engine.h"

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "model/qwen35.h"
#include "runtime/pipeline_place.h"
#include "runtime/pipeline_stage.h"

namespace runtime {
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
}  // namespace

// --- PipelineLink ------------------------------------------------------------------------

PipelineLink::PipelineLink(l0::Context& d0, l0::Context& d1, const model::ModelDesc& d, bool host)
    : PipelineLink(d0, d1, pp_landing_layout(d), host) {}

PipelineLink::PipelineLink(l0::Context& d0, l0::Context& d1, const PpLandingLayout& l, bool host)
    : layout(l),
      landing(d1, host ? l0::MemKind::Host : l0::MemKind::Device, layout.total, kPpLandingAlign),
      event(std::make_unique<l0::SyncEvent>(d0, std::vector<const l0::Context*>{&d0, &d1})) {}

StageLink PipelineLink::binding() const {
  StageLink s;
  uint8_t* base = landing.as<uint8_t>();
  s.land_resid = base;
  s.land_sumsq = base + layout.sumsq_off;
  s.resid_cap = layout.resid_bytes;
  s.sumsq_cap = layout.sumsq_bytes;
  s.event = event->handle();
  s.tap_stage = tap_stage ? tap_stage->ptr() : nullptr;
  return s;
}

size_t PipelineLink::bytes(uint32_t device) const {
  if (landing.kind() == l0::MemKind::Host) return 0;   // the host route: pinned host memory
  return device == 0 ? 0 : gs::buffer_bytes<l0::Mem, LinkSizes>(*this);   // device 1's
}

void PipelineLink::zero(l0::CmdList& imm1) {
  gs::zero<l0::Mem, LinkSizes>(*this, [&](l0::Mem& m) { imm1.fill(m.ptr(), 0u, m.size()); });
  event->host_reset();
}

// --- one device's half: runtime/pipeline_stage.h -------------------------------------

PipelineEngine::Stage& PipelineEngine::st(uint32_t dev) const {
  if (dev >= kPpDevices)
    throw std::out_of_range("runtime::PipelineEngine: device " + std::to_string(dev) +
                            " (two are built)");
  return *stages_[dev];
}

PipelineEngine::PipelineEngine(l0::Context& d0, l0::Context& d1,
                               std::vector<loader::LoadedModel> stages, uint32_t max_len,
                               const PipelineOptions& opt, KvCache kv, TapDrafter* drafter)
    : max_len_(max_len), opt_(opt), kv_(kv), drafter_(drafter) {
  if (stages.size() != kPpDevices)
    throw std::invalid_argument("runtime::PipelineEngine: " + std::to_string(stages.size()) +
                                " stage models (the pipeline has two)");
  if (d1.handle() != d0.handle())
    throw std::invalid_argument("runtime::PipelineEngine: device 1 is not a view of device 0's "
                                "Level Zero context");
  // P4: the hand-off writes device 1's memory from device 0 (the copy path's peer copy).
  // Refused here, by name, rather than as a fault on the first token. The host route crosses through host memory.
  if (!opt.host_landing && !d0.can_access_peer(d1))
    throw std::runtime_error(
        "--parallel pp: device 0 (" + d0.name() + ") cannot access device 1's memory "
        "(zeDeviceCanAccessPeer is false), and the hand-off writes it. Peer access needs "
        "the P2P-capable kernel and both cards under one root complex (docs/01-hardware.md); "
        "--pp-landing host crosses through host memory instead");
  const model::ModelDesc* desc = stages[0].desc;
  if (!desc || stages[1].desc != desc)
    throw std::invalid_argument("runtime::PipelineEngine: the two stage models are not one model");
  for (const loader::LoadedModel& m : stages)
    if (m.max_len != max_len)
      throw std::runtime_error("runtime::PipelineEngine: a stage model was loaded with max_len " +
                               std::to_string(m.max_len) + " but the engine was asked for " +
                               std::to_string(max_len));
  // the MTP head is device 1's, with lm_head
  // (runtime::place_stages); device 0 holds only a placeholder for lm_head.
  if (stages[0].mtp)
    throw std::invalid_argument("runtime::PipelineEngine: the MTP head belongs on device 1");
  if (drafter) {
    if (stages[1].mtp)
      throw std::invalid_argument("runtime::PipelineEngine: a tap drafter and the MTP head are two proposers - "
                                  "load the model without its head");
    if (drafter->max_k() == 0 || drafter->max_k() + 1 > TapVerifyDims::kSlots)
      throw std::invalid_argument("runtime::PipelineEngine: the drafter drafts " + std::to_string(drafter->max_k()) +
                                  " ids a block; the verify lists take 1.." + std::to_string(TapVerifyDims::kSlots - 1));
    if (stages[1].embed.size() != stages[0].embed.size())
      throw std::invalid_argument("runtime::PipelineEngine: device 1's stage holds no embedding replica for the "
                                  "drafter's draft list (runtime::place_stages(..., drafter = true))");
  }
  if (opt.timeout_ms == 0)
    throw std::invalid_argument("runtime::PipelineEngine: a hand-off needs a non-zero bound");
  const uint32_t split = static_cast<uint32_t>(stages[0].layer_small.size());
  const std::array<PpStage, kPpDevices> ranges = pp_stages(*desc, split);
  if (stages[1].layer_small.size() != ranges[1].layers())
    throw std::invalid_argument("runtime::PipelineEngine: stage 1 holds " +
                                std::to_string(stages[1].layer_small.size()) +
                                " layers, not the " + std::to_string(ranges[1].layers()) +
                                " of layers [" + std::to_string(split) + ", " +
                                std::to_string(desc->layers) + ")");
  stages_[0] = std::make_unique<Stage>(d0, std::move(stages[0]), max_len, ranges[0], kv);
  stages_[1] = std::make_unique<Stage>(d1, std::move(stages[1]), max_len, ranges[1], kv);
  link_ = std::make_unique<PipelineLink>(d0, d1, *desc, opt.host_landing);
  if (opt.host_landing && drafter_)   // device 0's taps cross through host memory too
    link_->tap_stage = std::make_unique<l0::Mem>(d0, l0::MemKind::Host, drafter_->taps().size());
  const StageLink binding = link_->binding();
  for (uint32_t i = 0; i < kPpDevices; ++i) {
    Stage& s = st(i);
    s.step.emplace(build_stage(s.ctx, s.model, s.buffers, s.range, binding));
  }
  // the head's buffers on device 1, device 0's verify slots, both devices' verify
  // lists at M = 1..kSlots and device 1's draft lists. Every list pair shares the one link:
  // only one pair runs at a time and the copy event is host-reset before each.
  if (st(1).model.mtp) {
    Stage& s0 = st(0);
    Stage& s1 = st(1);
    s1.mtp = std::make_unique<MtpBuffers>(
        d1, max_len, *desc, kv);
    s0.gdn_spec = std::make_unique<l0::Mem>(d0, l0::MemKind::Device, pp_gdn_spec_bytes(*desc, s0.range.gdn));
    s0.imm.fill(s0.gdn_spec->ptr(), 0u, s0.gdn_spec->size());
    for (uint32_t M = 1; M <= MtpBuffers::kSlots; ++M)
      for (uint32_t i = 0; i < kPpDevices; ++i) {
        Stage& s = st(i);
        s.verify.push_back(build_stage_verify(s.ctx, s.model, s.buffers, s.range, binding, M,
                                              s.mtp.get(), *s.spec()));
        // the deep list where the verify-attention table switches M at a depth.
        s.verify_deep.push_back(verify_deep_from(M) == kDpasNever
                                    ? nullptr
                                    : std::make_unique<CapturedStep>(build_stage_verify(
                                          s.ctx, s.model, s.buffers, s.range, binding, M, s.mtp.get(), *s.spec(),
                                          attn_forced(VerifyAttnForce::Dpas))));
      }
    for (uint32_t i = 0; i < kMaxDraft; ++i)
      s1.draft.push_back(build_stage_draft(s1.ctx, s1.model, s1.buffers, s1.range, *s1.mtp, i));
  }
  // each device's verify slots for 8 slots and its tap verify lists at M = 1..max_k + 1.
  if (drafter_) {
    for (uint32_t i = 0; i < kPpDevices; ++i) {
      Stage& s = st(i);
      s.gdn_spec = std::make_unique<l0::Mem>(s.ctx, l0::MemKind::Device,
                                             pp_gdn_spec_bytes(*desc, s.range.gdn, TapVerifyDims::kSlots));
      s.tv.gdn_spec = s.gdn_spec.get();
      s.tv.slots = TapVerifyDims::kSlots;
      s.tv.taps = i == 0 && link_->tap_stage ? link_->tap_stage.get() : &drafter_->taps();
      s.tv.layers = drafter_->tap_layers();
    }
    for (uint32_t M = 1; M <= drafter_->max_k() + 1; ++M)
      for (uint32_t i = 0; i < kPpDevices; ++i) {
        Stage& s = st(i);
        s.verify.push_back(build_stage_verify_taps(s.ctx, s.model, s.buffers, s.range, binding, s.tv, M));
        s.verify_deep.push_back(verify_deep_from(M) == kDpasNever
                                    ? nullptr
                                    : std::make_unique<CapturedStep>(build_stage_verify_taps(
                                          s.ctx, s.model, s.buffers, s.range, binding, s.tv, M,
                                          attn_forced(VerifyAttnForce::Dpas))));
      }
  }
  reset();
}

PipelineEngine::~PipelineEngine() {
  // Never free buffers under a running list (a failed step's survivor): bounded, and a
  // destructor does not throw. The prefill half first: its lists use the stages'
  // state.
  if (pf_) {
    try {
      pf_->settle(opt_.prefill_timeout_ms);
    } catch (...) {
    }
    pf_.reset();
  }
  for (uint32_t d = 0; d < kPpDevices; ++d) {
    try {
      if (stages_[d]) settle(d);
    } catch (...) {
    }
  }
}

void PipelineEngine::reset() {
  // A failed step may have left a list running past the fence bound: it must finish before
  // its buffers are rewritten under it.
  for (uint32_t d = 0; d < kPpDevices; ++d)
    if (!settle(d))
      throw std::runtime_error("runtime::PipelineEngine::reset: device " + std::to_string(d) +
                               "'s last step is still running after " +
                               std::to_string(opt_.timeout_ms) + " ms");
  // and a failed prefill's lists (released from any hand-off wait first).
  if (pf_) {
    if (!pf_->settle(opt_.prefill_timeout_ms))
      throw std::runtime_error("runtime::PipelineEngine::reset: a prefill list is still running after " +
                               std::to_string(opt_.prefill_timeout_ms) + " ms");
    pf_->zero();
  }
  snap_gdn_ = {};
  snap_conv_ = {};
  snap_hh_ = nullptr;
  snap_head_kv_ = nullptr;
  st(0).persist.zero(st(0).imm);
  st(1).persist.zero(st(1).imm);
  // and the MTP state (Engine::reset's mtp_->zero), on both devices.
  if (st(1).mtp) st(1).mtp->zero(st(1).imm);
  for (uint32_t d = 0; d < kPpDevices; ++d)   // device 1 holds its own slots with a drafter
    gs::zero<l0::Mem, StageSizes>(st(d), [&](l0::Mem& m) { st(d).imm.fill(m.ptr(), 0u, m.size()); });
  if (drafter_) drafter_->reset(st(1).imm);   // a cold drafter
  verify_k_ = kNoVerify;
  draft_ids_.clear();
  link_->zero(st(1).imm);
  broken_ = false;
  drop_next_ = false;
}

const PpStage& PipelineEngine::stage(uint32_t dev) const { return st(dev).range; }
const CapturedStep& PipelineEngine::step(uint32_t dev) const { return *st(dev).step; }
DecodeBuffers& PipelineEngine::buffers(uint32_t dev) { return st(dev).buffers; }
const Control& PipelineEngine::control(uint32_t dev) const { return *st(dev).ctl; }
const loader::LoadedModel& PipelineEngine::model(uint32_t dev) const { return st(dev).model; }
l0::Context& PipelineEngine::context(uint32_t dev) const { return st(dev).ctx; }
uint32_t PipelineEngine::pos() const { return st(1).ctl->pos; }

bool PipelineEngine::settle(uint32_t dev) {
  if (!pending_[dev]) return true;
  if (st(dev).fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull)) pending_[dev] = false;
  return !pending_[dev];
}

void PipelineEngine::fail(const std::string& what) {
  broken_ = true;
  throw std::runtime_error("pipeline hand-off: " + what +
                           ". The session's state is not valid; reset() before the next step");
}

void PipelineEngine::step_once() { run_pair(st(0).step->list, st(1).step->list, "step"); }

void PipelineEngine::run_pair(l0::CmdList& list0, l0::CmdList& list1, const char* what) {
  if (broken_)
    throw std::runtime_error("pipeline: a hand-off failed earlier in this session; reset() first");
  Stage& s0 = st(0);
  Stage& s1 = st(1);
  const size_t pos = s1.ctl->pos, n = s1.ctl->n_active;
  if (pos + n > size_t(max_len_))
    throw std::runtime_error(
        "runtime::PipelineEngine: pos " + std::to_string(pos) + " + n_active " +
        std::to_string(n) + " exceeds max_len " + std::to_string(max_len_) +
        " - the KV cache and the RoPE table stop there. Start a new session with reset(), or"
        " load with a larger max_len.");
  link_->event->host_reset();
  const bool send = !drop_next_;
  drop_next_ = false;
  if (send) {
    s0.queue.execute(list0, &s0.fence);
    pending_[0] = true;
  }
  s1.queue.execute(list1, &s1.fence);
  pending_[1] = true;
  if (!settle(1)) {
    // Device 1 is still waiting (on the event device 0 never signalled). Release it so its
    // queue drains on garbage instead of holding the device, then report.
    link_->event->host_signal();
    const bool drained = settle(1);
    settle(0);
    fail(std::string("device 1's ") + what + " did not finish within " + std::to_string(opt_.timeout_ms) +
         " ms - device 0's residual never arrived" +
         " (the cross-device event was not signalled; device 1 " +
         (drained ? "released" : "did not drain either") + ")" +
         (send ? "" : " [device 0's list was not submitted: drop_next_handoff()]"));
  }
  if (!settle(0))
    fail(std::string("device 0's ") + what + " did not finish within " + std::to_string(opt_.timeout_ms) + " ms");
  // The token's way back: device 1's argmax advanced pos and wrote the id;
  // device 0 reads both from its own block on the next step.
  std::memcpy(s0.ctl, s1.ctl, sizeof(Control));
}

void PipelineEngine::set_token(uint32_t id) {
  if (id >= model::Qwen35::kVocab)
    throw std::runtime_error("runtime::PipelineEngine::set_token: id " + std::to_string(id) +
                             " is outside the vocabulary");
  st(0).ctl->cur_token[0] = id;
  st(1).ctl->cur_token[0] = id;
}

void PipelineEngine::ingest(const std::vector<uint32_t>& ids) {
  for (uint32_t id : ids) {
    for (uint32_t d = 0; d < kPpDevices; ++d) st(d).ctl->n_active = 1;
    set_token(id);
    if (spec_on())
      mtp_step1();   // Engine's rule - the head's KV stays filled (the drafter's ring)
    else
      step_once();
  }
}

std::vector<uint32_t> PipelineEngine::generate(uint32_t n,
                                               const std::function<void(uint32_t)>& on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  for (uint32_t d = 0; d < kPpDevices; ++d) st(d).ctl->n_active = 1;
  double fence_ms = 0.0;
  const Clock::time_point t0 = Clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t id = st(1).ctl->cur_token[0];   // == device 0's after the mirror
    const Clock::time_point f0 = Clock::now();
    if (spec_on())
      mtp_step1();
    else
      step_once();
    fence_ms += ms_since(f0);
    out.push_back(id);
    if (on_token) on_token(id);
  }
  last_gen_ms_ = ms_since(t0);
  last_fence_ms_ = fence_ms;
  last_tok_per_s_ = (n != 0 && last_gen_ms_ > 0.0) ? double(n) * 1000.0 / last_gen_ms_ : 0.0;
  return out;
}

// --- snapshots, in the single-card layout --------------------------------------------

size_t PipelineEngine::state_bytes() const {
  size_t t = 0;
  for (uint32_t d = 0; d < kPpDevices; ++d)
    t += st(d).persist.gdn_state.size() + st(d).persist.conv_ring.size();
  if (mtp()) t += size_t(st(0).model.desc->hidden) * 2;   // hh row 0, last
  if (drafter_) t += drafter_->ring_bytes();               // the drafter's ring, last
  return t;
}

size_t PipelineEngine::kv_bytes(uint32_t n_pos) const {
  const model::ModelDesc& d = *st(0).model.desc;
  return 2 * st(0).persist.kv_lay.pos_bytes() * (size_t(d.fa_layers) + (mtp() ? 1 : 0)) * n_pos;
}

size_t PipelineEngine::slot_bytes() const {
  const model::ModelDesc& d = *st(0).model.desc;
  return size_t(d.gdn_layers) * d.gdn_v_heads * model::Qwen35::kGdnHeadDim * model::Qwen35::kGdnHeadDim * 4;
}

// The GDN state save_state reads on device `dev`: inside a mid-prompt hook the block end's
// shadow, else the live slot - slot 0 is the stage's gdn_state, slot s > 0 the stage's
// slice at (s - 1) whole-model slots into its verify slots (gdn_live is 0 unless
// a commit moved it).
const l0::Mem& PipelineEngine::live_gdn(uint32_t dev) const {
  if (snap_gdn_[dev]) return *snap_gdn_[dev];
  return st(dev).persist.gdn_state;
}

void PipelineEngine::save_state(void* host) const {
  // Inside a mid-prompt block hook the block end's shadows, else the live state;
  // the same bytes in the same order either way.
  const auto gdn = [&](uint32_t d) -> const void* {
    const uint32_t live = spec_on() && !snap_gdn_[d] ? st(d).ctl->gdn_live % gdn_slots() : 0;
    if (live == 0) return live_gdn(d).ptr();
    return st(d).spec()->as<uint8_t>() + size_t(live - 1) * slot_bytes();
  };
  const auto conv = [&](uint32_t d) -> const l0::Mem& {
    return snap_conv_[d] ? *snap_conv_[d] : st(d).persist.conv_ring;
  };
  auto* h = static_cast<uint8_t*>(host);
  for (uint32_t d = 0; d < kPpDevices; ++d) {   // every GDN layer's state, device 0's first
    st(d).imm.copy(h, gdn(d), st(d).persist.gdn_state.size());
    h += st(d).persist.gdn_state.size();
  }
  for (uint32_t d = 0; d < kPpDevices; ++d) {   // then every conv ring
    st(d).imm.copy(h, conv(d).ptr(), st(d).persist.conv_ring.size());
    h += st(d).persist.conv_ring.size();
  }
  if (mtp())   // then the head's input hidden h_{pos-1} (Engine's MTP layout)
    st(1).imm.copy(h, snap_hh_ ? snap_hh_->ptr() : st(1).mtp->hh.ptr(),
                   size_t(st(1).model.desc->hidden) * 2);
  // then the drafter's ring (Engine's layout). Inside a mid-prompt hook it is the ring at the block end:
  // the prefill projects a chunk's rows once both devices have finished it, before that chunk's hook runs, and
  // nothing else writes the ring while later chunks run.
  if (drafter_) drafter_->save_ring(st(1).imm, h);
}

void PipelineEngine::load_state(const void* host, uint32_t pos) {
  if (pos > max_len_)
    throw std::runtime_error("runtime::PipelineEngine::load_state: pos " + std::to_string(pos) +
                             " exceeds max_len " + std::to_string(max_len_));
  const auto* h = static_cast<const uint8_t*>(host);
  for (uint32_t d = 0; d < kPpDevices; ++d) {
    st(d).imm.copy(st(d).persist.gdn_state.ptr(), h, st(d).persist.gdn_state.size());
    h += st(d).persist.gdn_state.size();
  }
  for (uint32_t d = 0; d < kPpDevices; ++d) {
    st(d).imm.copy(st(d).persist.conv_ring.ptr(), h, st(d).persist.conv_ring.size());
    h += st(d).persist.conv_ring.size();
  }
  if (mtp()) {   // the head's hidden row; the state went into slot 0 on both
    st(1).imm.copy(st(1).mtp->hh.ptr(), h, size_t(st(1).model.desc->hidden) * 2);
    for (uint32_t d = 0; d < kPpDevices; ++d) st(d).ctl->gdn_live = 0;
    verify_k_ = kNoVerify;
  }
  if (drafter_) {   // the ring; the state went into slot 0 on both
    drafter_->load_ring(st(1).imm, h);
    for (uint32_t d = 0; d < kPpDevices; ++d) st(d).ctl->gdn_live = 0;
    verify_k_ = kNoVerify;
  }
  // pos moves on both devices, together. cur_token is not restored
  // (ingest at least one id after a restore), as on one card.
  for (uint32_t d = 0; d < kPpDevices; ++d) {
    st(d).ctl->pos = pos;
    st(d).ctl->n_active = 0;
  }
}

namespace {
struct KvRun {
  uint32_t dev;
  uint8_t* ptr;
  size_t bytes;
  bool head;   // the MTP head's layer
};
}  // namespace

// Engine::kv_runs' order over two devices (runtime::pp_kv_runs, device-free and host-tested):
// per tensor (K, V) every layer's rows - device 0's layers, then device 1's, which is the
// model's FA order - then (MTP on) the head's layer, then at int8 every layer's
// scales the same way. Resolved here to device pointers.
static std::vector<KvRun> resolve_kv_runs(const std::array<const PersistentBuffers*, kPpDevices>& p,
                                          const MtpBuffers* head, uint32_t begin, uint32_t end) {
  std::vector<KvRun> runs;
  for (const PpKvRun& r :
       pp_kv_runs({p[0]->kv_lay, p[1]->kv_lay}, head ? &head->kv_lay : nullptr, begin, end)) {
    const l0::Mem& m = r.head ? (r.tensor == 0 ? head->kv_k : head->kv_v)
                              : (r.tensor == 0 ? p[r.device]->kv_k : p[r.device]->kv_v);
    runs.push_back({r.device, m.as<uint8_t>() + r.offset, r.bytes, r.head});
  }
  return runs;
}

void PipelineEngine::save_kv(uint32_t begin, uint32_t end, void* host) const {
  if (begin > end || end > max_len_)
    throw std::runtime_error("runtime::PipelineEngine::save_kv: range [" + std::to_string(begin) +
                             ", " + std::to_string(end) + ") is not within [0, max_len " +
                             std::to_string(max_len_) + ")");
  if (begin == end) return;
  const std::vector<KvRun> runs =
      resolve_kv_runs({&st(0).persist, &st(1).persist}, st(1).mtp.get(), begin, end);
  auto* h = static_cast<uint8_t*>(host);
  for (const KvRun& r : runs) {
    st(r.dev).imm.copy(h, r.ptr, r.bytes);
    h += r.bytes;
  }
  // Inside a mid-prompt hook (MTP on): the head's row snap_end_ - 1 as it stood at the block
  // end - the next chunk, which may be running, rewrites it (see snap_head_kv_).
  if (snap_head_kv_ && begin < snap_end_ && snap_end_ <= end) {
    const std::array<HeadRowPart, 4> parts = head_row_parts(*st(1).mtp, snap_end_ - 1);
    h = static_cast<uint8_t*>(host);
    for (const KvRun& r : runs) {
      if (r.head) {
        const size_t unit = r.bytes / (end - begin);
        for (const HeadRowPart& part : parts)
          if (part.bytes == unit && r.ptr + size_t(snap_end_ - 1 - begin) * unit == part.dev)
            st(1).imm.copy(h + size_t(snap_end_ - 1 - begin) * unit,
                           snap_head_kv_->as<uint8_t>() + part.shadow_off, unit);
      }
      h += r.bytes;
    }
  }
}

std::array<PipelineEngine::HeadRowPart, 4> PipelineEngine::head_row_parts(const MtpBuffers& m, uint32_t pos) {
  const KvLayout& L = m.kv_lay;
  const size_t rb = L.row_bytes(), sb = L.scale_row_bytes();
  return {{{m.kv_k.as<uint8_t>() + L.rows_offset(0) + size_t(pos) * rb, 0, rb},
           {m.kv_v.as<uint8_t>() + L.rows_offset(0) + size_t(pos) * rb, rb, rb},
           {m.kv_k.as<uint8_t>() + L.scales_offset(0) + size_t(pos) * sb, 2 * rb, sb},
           {m.kv_v.as<uint8_t>() + L.scales_offset(0) + size_t(pos) * sb, 2 * rb + sb, sb}}};
}

size_t PipelineEngine::head_row_bytes(const MtpBuffers& m) { return 2 * m.kv_lay.pos_bytes(); }

void PipelineEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  if (begin > end || end > max_len_)
    throw std::runtime_error("runtime::PipelineEngine::load_kv: range [" + std::to_string(begin) +
                             ", " + std::to_string(end) + ") is not within [0, max_len " +
                             std::to_string(max_len_) + ")");
  if (begin == end) return;
  const std::vector<KvRun> runs =
      resolve_kv_runs({&st(0).persist, &st(1).persist}, st(1).mtp.get(), begin, end);
  const auto* h = static_cast<const uint8_t*>(host);
  for (const KvRun& r : runs) {
    st(r.dev).imm.copy(r.ptr, h, r.bytes);
    h += r.bytes;
  }
}

std::vector<float> PipelineEngine::read_logits() const {
  std::vector<float> out(model::Qwen35::kVocab);
  st(1).imm.copy(out.data(), st(1).buffers.logits.ptr(), out.size() * sizeof(float));
  return out;
}

// --- MTP across the split ---------------------------------------------------------

bool PipelineEngine::mtp() const { return stages_[1] && stages_[1]->mtp != nullptr; }

void PipelineEngine::require_mtp(const char* what) const {
  if (!mtp())
    throw std::runtime_error(std::string("runtime::PipelineEngine::") + what +
                             ": MTP is off - load the model with its head (loader::load(..., mtp"
                             " = true)) before place_stages");
}

MtpBuffers* PipelineEngine::mtp_buffers() { return mtp() ? st(1).mtp.get() : nullptr; }

void PipelineEngine::require_spec(const char* what) const {
  if (!spec_on())
    throw std::runtime_error(std::string("runtime::PipelineEngine::") + what +
                             ": no proposer - load the model with its MTP head, or build the engine with a "
                             "drafter (--spec dflash)");
}

uint32_t PipelineEngine::gdn_slots() const {
  return mtp() ? MtpBuffers::kSlots : drafter_ ? TapVerifyDims::kSlots : 1;
}

uint32_t PipelineEngine::max_draft() const { return mtp() ? kMaxDraft : drafter_ ? drafter_->max_k() : 0; }

uint32_t PipelineEngine::verify_deep_from(uint32_t M) const {
  const model::ModelDesc& d = *st(1).model.desc;
  return verify_attn_deep_from(M, st(1).buffers.kv_lay.form == KvCache::Int8, d.fa_q_heads, d.fa_kv_heads);
}

const CapturedStep& PipelineEngine::verify_step(uint32_t dev, uint32_t M) const {
  require_spec("verify_step");
  return st(dev).verify.at(M - 1);
}

const CapturedStep& PipelineEngine::draft_step(uint32_t i) const {
  require_mtp("draft_step");
  return st(1).draft.at(i);
}

uint32_t PipelineEngine::max_verify_k() const {
  const uint32_t pos = st(1).ctl->pos;
  // a drafter's verify needs no h_{pos-1}, so pos 0 drafts too (Engine's rule).
  if (!spec_on() || (mtp() && pos == 0) || pos + 1 >= max_len_) return 0;
  return std::min<uint32_t>(max_draft(), max_len_ - pos - 1);
}

const uint32_t* PipelineEngine::verify_ids() const { return st(1).ctl->out_token; }

uint32_t PipelineEngine::pending() const { return st(1).ctl->cur_token[0]; }

void PipelineEngine::set_draft_input(uint32_t i, uint32_t id) {
  const uint32_t n = std::max<uint32_t>(kMaxDraft, max_draft());
  if (i >= n || id >= model::Qwen35::kVocab)
    throw std::runtime_error("runtime::PipelineEngine::set_draft_input: draft " + std::to_string(i) +
                             " id " + std::to_string(id) + " is outside [0, " +
                             std::to_string(n) + ") x the vocabulary");
  for (uint32_t d = 0; d < kPpDevices; ++d) st(d).ctl->cur_token[1 + i] = id;
}

void PipelineEngine::read_logits_into(float* host, uint32_t rows) const {
  if (rows == 0 || rows > std::max<uint32_t>(MtpBuffers::kSlots, max_draft() + 1))
    throw std::runtime_error("runtime::PipelineEngine::read_logits_into: rows " + std::to_string(rows));
  st(1).imm.copy(host, st(1).buffers.logits.ptr(), size_t(rows) * model::Qwen35::kVocab * sizeof(float));
}

void PipelineEngine::read_draft_logits_into(float* host, uint32_t i) const {
  require_mtp("read_draft_logits_into");
  if (i >= kMaxDraft) throw std::runtime_error("runtime::PipelineEngine::read_draft_logits_into: row " + std::to_string(i));
  st(1).imm.copy(host, st(1).mtp->logits.as<float>() + size_t(i) * model::Qwen35::kVocab,
                 model::Qwen35::kVocab * sizeof(float));
}

float* PipelineEngine::host_rows(size_t floats) {
  if (!host_rows_ || host_rows_->size() < floats * sizeof(float))
    host_rows_ = std::make_unique<l0::Mem>(st(1).ctx, l0::MemKind::Host, floats * sizeof(float));
  return host_rows_->as<float>();
}

void PipelineEngine::run_one(uint32_t dev, l0::CmdList& list, const char* what) {
  if (broken_)
    throw std::runtime_error("pipeline: a hand-off failed earlier in this session; reset() first");
  Stage& s = st(dev);
  s.queue.execute(list, &s.fence);
  pending_[dev] = true;
  if (!settle(dev))
    fail("device " + std::to_string(dev) + "'s " + what + " did not finish within " +
         std::to_string(opt_.timeout_ms) + " ms");
}

void PipelineEngine::draft(uint32_t k, const std::function<uint32_t(uint32_t)>& pick) {
  require_mtp("draft");
  const uint32_t pos = st(1).ctl->pos;
  if (k == 0 || k > kMaxDraft || k > max_verify_k())
    throw std::runtime_error("runtime::PipelineEngine::draft: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) +
                             "] at pos " + std::to_string(pos));
  Stage& s1 = st(1);
  Control* hctl = s1.mtp->hctl.as<Control>();
  const size_t row = size_t(s1.model.desc->hidden) * 2;
  // Engine::draft: the chain starts at h_{pos-1} (hh row 0), draft i at position pos - 1 + i.
  s1.imm.copy(s1.mtp->dh.ptr(), s1.mtp->hh.ptr(), row);
  hctl->pos = pos - 1;
  hctl->n_active = 1;
  hctl->cur_token[0] = s1.ctl->cur_token[0];
  draft_ids_.clear();
  for (uint32_t i = 0; i < k; ++i) {
    run_one(1, s1.draft[i].list, "draft list");
    uint32_t d = hctl->out_token[0];
    if (pick) {
      d = pick(i);
      if (d >= model::Qwen35::kVocab)
        throw std::runtime_error("runtime::PipelineEngine::draft: picked id " + std::to_string(d) +
                                 " is outside the vocabulary");
      hctl->cur_token[0] = d;   // the next draft list's input
    }
    draft_ids_.push_back(d);
    for (uint32_t dev = 0; dev < kPpDevices; ++dev) st(dev).ctl->cur_token[1 + i] = d;
  }
}

void PipelineEngine::verify(uint32_t k) {
  require_spec("verify");
  const uint32_t pos = st(1).ctl->pos;
  if (k > max_draft() || (mtp() && pos == 0) || size_t(pos) + k + 1 > max_len_)
    throw std::runtime_error("runtime::PipelineEngine::verify: k " + std::to_string(k) + " at pos " +
                             std::to_string(pos) + " (max_verify_k() = " +
                             std::to_string(max_verify_k()) + "; k <= " + std::to_string(max_draft()) +
                             ", pos >= 1 with the MTP head, and pos + k + 1 <= max_len " +
                             std::to_string(max_len_) + ")");
  for (uint32_t r = 0; r <= k; ++r)
    if (st(1).ctl->cur_token[r] >= model::Qwen35::kVocab || st(0).ctl->cur_token[r] != st(1).ctl->cur_token[r])
      throw std::runtime_error("runtime::PipelineEngine::verify: row " + std::to_string(r) + "'s id " +
                               std::to_string(st(1).ctl->cur_token[r]) +
                               " is outside the vocabulary or not on both devices");
  for (uint32_t d = 0; d < kPpDevices; ++d) st(d).ctl->n_active = k + 1;
  if (mtp()) {
    // The head's KV fill of the same rows at pos - 1 .. pos + k - 1 (build_verify's tail).
    Control* hctl = st(1).mtp->hctl.as<Control>();
    hctl->pos = pos - 1;
    hctl->n_active = k + 1;
    for (uint32_t r = 0; r <= k; ++r) hctl->cur_token[r] = st(1).ctl->cur_token[r];
  }
  verify_pos_ = pos;
  verify_k_ = k;
  // both devices' deep lists (DPAS bound) once row 0's keys reach the table's threshold.
  const bool deep = verify_deep_from(k + 1) != kDpasNever && pos + 1 >= verify_deep_from(k + 1);
  run_pair(deep ? st(0).verify_deep[k]->list : st(0).verify[k].list,
           deep ? st(1).verify_deep[k]->list : st(1).verify[k].list, "verify");
  // Device 1's argmax advanced pos by k + 1 and wrote the rows' ids: device 0 mirrors it, as
  // after a step; commit() sets the real pos on both.
  std::memcpy(st(0).ctl, st(1).ctl, sizeof(Control));
}

void PipelineEngine::commit(uint32_t j, uint32_t next_token) {
  require_spec("commit");
  if (verify_k_ == kNoVerify || j > verify_k_)
    throw std::runtime_error("runtime::PipelineEngine::commit: j " + std::to_string(j) +
                             (verify_k_ == kNoVerify ? " with no verify() pending"
                                                     : " exceeds the last verify's k " +
                                                           std::to_string(verify_k_)));
  if (next_token >= model::Qwen35::kVocab)
    throw std::runtime_error("runtime::PipelineEngine::commit: next_token " + std::to_string(next_token) +
                             " is outside the vocabulary");
  Stage& s1 = st(1);
  const size_t row = size_t(s1.model.desc->hidden) * 2;
  // Row j's GDN state is slot (live + j) % slots on BOTH devices (each holds its own layers'
  // slots); row j's hidden (hh row 1 + j, device 1) is the next iteration's h_{pos-1}.
  if (mtp()) s1.imm.copy(s1.mtp->hh.ptr(), s1.mtp->hh.as<uint8_t>() + (1 + size_t(j)) * row, row);
  for (uint32_t d = 0; d < kPpDevices; ++d) {
    Control* c = st(d).ctl;
    c->gdn_live = (c->gdn_live + j) % gdn_slots();
    c->pos = verify_pos_ + j + 1;
    c->n_active = 1;
    c->cur_token[0] = next_token;
  }
  verify_k_ = kNoVerify;
  // the committed rows' taps (rows 0..j: positions verify_pos_ .. + j) into the drafter's ring, on device
  // 1, before anything rewrites the taps (Engine::commit's rule).
  if (drafter_) run_one(1, drafter_->projection(verify_pos_, j + 1), "drafter projection");
}

const dflash::DFlashDraftOut& PipelineEngine::draft_tap(uint32_t k, float temperature, uint64_t seed) {
  if (!drafter_) throw std::runtime_error("runtime::PipelineEngine::draft_tap: no drafter (--spec dflash)");
  if (k == 0 || k > max_verify_k())
    throw std::runtime_error("runtime::PipelineEngine::draft_tap: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "] at pos " +
                             std::to_string(pos()));
  const dflash::DFlashDraftOut& o =
      drafter_->draft_with([this](l0::CmdList& list) { run_one(1, list, "draft list"); }, k, temperature, seed);
  // Device 1's list wrote the drafts into its cur_token[1..k]; device 0's verify list reads its own block.
  for (uint32_t i = 1; i <= k; ++i) st(0).ctl->cur_token[i] = st(1).ctl->cur_token[i];
  return o;
}

void PipelineEngine::drafter_project(const void* staging, uint32_t pos, uint32_t n) {
  const size_t row = drafter_->tap_layers().size() * size_t(st(1).model.desc->hidden) * 2;
  for (uint32_t r = 0; r < n; r += 8) {
    const uint32_t g = std::min<uint32_t>(8, n - r);
    st(1).imm.copy(drafter_->taps().ptr(), static_cast<const uint8_t*>(staging) + size_t(r) * row, size_t(g) * row);
    run_one(1, drafter_->projection(pos + r, g), "drafter projection");
  }
}

void PipelineEngine::mtp_step1() {
  if (drafter_) {   // Engine's rule - verify(0) + commit(0) at every pos, the projection in commit
    verify(0);
    commit(0, st(1).ctl->out_token[0]);
    return;
  }
  if (st(1).ctl->pos == 0) {
    // No h_{-1}: the plain lists (slot 0, live 0 at pos 0), then the step's final-normed
    // hidden into hh row 0 - Engine::mtp_step1.
    if (st(1).ctl->gdn_live != 0) mtp_normalise_live();
    for (uint32_t d = 0; d < kPpDevices; ++d) st(d).ctl->n_active = 1;
    step_once();
    st(1).imm.copy(st(1).mtp->hh.ptr(), st(1).buffers.x.ptr(), size_t(st(1).model.desc->hidden) * 2);
    return;
  }
  verify(0);
  commit(0, st(1).ctl->out_token[0]);
}

void PipelineEngine::mtp_normalise_live() {
  if (!spec_on()) return;
  const uint32_t live = st(1).ctl->gdn_live % gdn_slots();
  if (live != 0)
    for (uint32_t d = 0; d < kPpDevices; ++d) {
      Stage& s = st(d);
      s.imm.copy(s.persist.gdn_state.ptr(), s.spec()->as<uint8_t>() + size_t(live - 1) * slot_bytes(),
                 s.persist.gdn_state.size());
    }
  for (uint32_t d = 0; d < kPpDevices; ++d) st(d).ctl->gdn_live = 0;
}

void PipelineEngine::mtp_before_prefill() {
  if (!spec_on()) return;
  mtp_normalise_live();
  verify_k_ = kNoVerify;
}

MemoryComponents PipelineEngine::memory_use(uint32_t dev) const {
  static_assert(gs::buffers_problem<l0::Mem, PipelineEngine>().empty(), gs::buffers_problem<l0::Mem, PipelineEngine>());
  // here: Stage is private to the engine: its own allocations are StageSizes', one of each name.
  static_assert(gs::buffers_problem<l0::Mem, Stage, StageSizes>().empty(),
                gs::buffers_problem<l0::Mem, Stage, StageSizes>());
  const Stage& s = st(dev);
  MemoryComponents c;
  c.model = model_device_bytes(s.model);
  c.kv = s.persist.kv_k.size() + s.persist.kv_v.size();
  c.decode_state = s.persist.bytes() - c.kv + s.scratch.bytes() + link_->bytes(dev);
  // the MTP state (device 1's MtpBuffers, device 0's verify slots) is decode
  // state, as in Engine::memory_use.
  c.decode_state += (s.mtp ? s.mtp->bytes() : 0) + gs::buffer_bytes<l0::Mem, StageSizes>(s);
  if (dev == kPpDevices - 1 && drafter_) c.drafter = drafter_->bytes();
  if (pf_) {   // the prefill half, once prepared
    const MemoryComponents p = pf_->memory(dev);
    c.prefill_scratch += p.prefill_scratch;
    c.int8 += p.int8;
    c.decode_state += p.decode_state;
  }
  return c;
}

std::string PipelineEngine::memory_line(uint32_t dev) const {
  const std::string label = "memory, device " + std::to_string(dev);
  return format_memory(label.c_str(), memory_use(dev), st(dev).ctx.memory_bytes());
}

}  // namespace runtime
