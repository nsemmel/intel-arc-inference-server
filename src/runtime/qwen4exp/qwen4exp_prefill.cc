#include "runtime/qwen4exp/qwen4exp_prefill.h"

#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <tuple>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "kernels/tp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/error.h"
#include "loader/qwen4exp_layout.h"
#include "runtime/control.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/int8.h"
#include "runtime/prefill/profile.h"
#include "runtime/qwen4exp/qwen4exp_prefill_gdn.h"
#include "runtime/tap_drafter.h"

// qwen4exp_prefill.cc - Qwen3.8-Flash-Next's prefill chunk on one device (qwen4exp_prefill.h has the walk in one
// table). Every binding site names the kernel it honours; argument orders are each __kernel's, in
// src/kernels/qwen4exp/{q4_pf_moe,q4_pf_attn,q4_pf_ple,q4_hc,q4_qsa,q4_ple,q4_moe}.cl and the reused sources
// (prefill/pf_embed.cl, pf_gemv_bf16.cl, pf_dequant_slab.cl, pf_attn_prep.cl, pf_attn.cl, pf_flash_attn.cl,
// pf_gemm.cl, pf_moe_gemm.cl, slab_dequant_int4.cl, slab_bf16.cl).
namespace runtime::qwen4exp {
namespace {

namespace kq = kernels::qwen4exp;
using kq::HcSrc;
using prefill::arg_val;
using prefill::Phase;
using prefill::PtrArg;

// The constants qwen4exp_sizes.h spells device-free, held to the kernels' host mirror here.
static_assert(kPfC == kq::kPfC && kPfCWide == kq::kPfCWide && kPfCMax == kq::kPfCMax && kPfTm == kq::kPfTm && kPfSlab == kq::kPfSlab &&
                  kPfBatchBytes == kq::kPfBatchBytes,
              "runtime/qwen4exp/qwen4exp_sizes.h and kernels/qwen4exp_kernels.h disagree on the prefill chunk");
static_assert(kq::kPfTm == kernels::pf_moe::kTileM, "the grouped GEMM's tile is pf_moe_gemm's TM");
static_assert(kq::kPfSlab == kernels::kPfSlabWidth, "a whole slab is pf_gemm's 1024 columns");
static_assert(kRouteWords == kq::route::kWords && kListRow == kq::kListRow && kCountWord == kq::kCountWord,
              "the route / selection rows moved");
static_assert(kPfDenseLast + 1 == kq::kTopBlocks * kq::kBlock + 3, "the dense range is the rows seeing <= 2051 positions");
static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(Control, n_active) == kernels::ctrl_index::kNActive * 4,
              "runtime::Control and CTRL_DEFINES disagree");

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::qwen4exp::prefill_chunk: " + what);
}
uint8_t* at(const l0::Mem& m, size_t off) { return static_cast<uint8_t*>(m.ptr()) + off; }

class Walk {
 public:
  Walk(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
       const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t pos, uint32_t C, const l0::Mem* injected,
       bool two_cards, const Qwen4ExpMtpPrefill* mtp, const Control* ctl, const uint32_t* ids, const Q4TpPrefill* tp,
       const Q4PfRing* ring, const Q4PfOwnRows* own = nullptr, const Q4PfTaps* taps = nullptr,
       const void* ple_stage = nullptr, bool rsplit = false, uint32_t rows = 0)
      : cx_(cx), kc_(kc), s_(s), m_(m), part_(part), d_(m.desc), c_(tp ? *tp->card : m.desc), bp_(&b), pos_(pos), C_(C),
        injected_(injected), two_(two_cards), dense_(pf_dense_rows(pos, C)), mtp_(mtp), ctl_(ctl),
        ids_(ids), tp_(tp), ring_(ring), own_(own), taps_(taps), ple_stage_(ple_stage), split_(tp && tp_split_rows(pos, C)),
        ctrl_(ctl), rows_(C),
        R_(tp && tp->rows ? tp->rows : rows ? rows : s.rows), wide_(C > kPfC), rsplit_(tp && rsplit),
        r0_(rsplit_ && tp->rank == 1 ? tp_rows_cut(C) : 0),
        mine_(!rsplit_ ? C : tp->rank == 1 ? C - tp_rows_cut(C) : tp_rows_cut(C)) {}

  void run() {
    begin();
    for (uint32_t l = part_.first; l < part_.end; ++l) layer(l);
    end();
  }

  // A pass (prefill_pass, or a pass a chunk of prefill_pair_pp / prefill_pair_tp): its runs; the chunk's state is the
  // first run's, its rows the pass's. Under tp the indexer is not split by rows (each run selects its own rows).
  void set_runs(std::span<const Q4PfRun> runs, const std::function<void(uint32_t, uint32_t, bool)>& before) {
    runs_ = runs;
    before_ = before;
    split_ = false;
  }
  // `fn` once (a chunk), or once a run (a pass) with the run's state, rows and first row selected - each run's after
  // prefill_pass's `before` for run h, layer `l` (the head's pass: the layers' count) and `ple` (the PLE prologue)
  template <class F>
  void run_each(F&& fn, uint32_t l, bool ple = false) {
    if (runs_.empty()) return fn();
    const auto was = std::tuple{bp_, pos_, C_, dense_, ctl_, ids_, ple_stage_, mtp_, rows_};
    for (uint32_t h = 0; h < runs_.size(); ++h) {
      const Q4PfRun& r = runs_[h];
      if (before_) before_(h, l, ple);
      bp_ = r.b;
      pos_ = r.pos;
      C_ = r.C;
      dense_ = pf_dense_rows(r.pos, r.C);
      ctrl_ = ctl_ = r.ctl;
      ids_ = r.ids;
      ple_stage_ = r.ple_stage;
      mtp_ = r.mtp;
      rows_ = r.C;
      ro_ = r.row0;
      fn();
    }
    std::tie(bp_, pos_, C_, dense_, ctl_, ids_, ple_stage_, mtp_, rows_) = was;
    ctrl_ = ctl_;
    ro_ = 0;
  }
  // `m`'s rows from the run's first row of the pass (row pitch `row` bytes; the chunk's from row 0)
  uint8_t* run_rows(const l0::Mem& m, size_t row) const { return at(m, size_t(ro_) * row); }
  uint8_t* idx_q_() const { return run_rows(s_.idx_q, size_t(d_.idx_heads) * d_.idx_dim * 4); }

  // run() a piece at a time (prefill_pair_pp): begin, layer(l) for each of the part's layers, end.
  void begin() {
    check();
    ring_begin();
    if (part_.device == 0 || tp_) {
      // pf_embed_gather(ids, embed, resid, m_count) - grid (1, C): the rows into x; layer 0's combine _E repeats them
      // (tp: each card from the table it reads, card 1 card 0's over peer access)
      launch(kc_(kq::pf_embed_variant(sh()), "pf_embed_gather"), 1, C_, 1,
             {PtrArg(ids_), PtrArg(tp_ ? tp_->embed : part_.embed->ptr()), PtrArg(x_()), arg_val(C_)});
      src_ = HcSrc::Embed;
    } else {
      src_ = HcSrc::None;   // device 1: H landed materialised
    }
  }
  void end() {
    if (two_ && part_.device == 0) combine(moe_src(), false, nullptr);   // _Y_NN (dense: _S1_NN): H crosses
    if (mtp_) mtp_pass();
    if (!runs_.empty()) return;
    const size_t want =
        tp_ ? prefill_device_launches(c_, model::Q4Placement::one(c_), 0, pos_, C_, false, false, false) + w4a8_launches()
            : prefill_device_launches(d_, b().placement, part_.device, pos_, C_, injected_ != nullptr, mtp_ != nullptr,
                                      !keep_moe_output_) +
                  taps_here();
    const size_t expected = want - resident_launches();
    require(n_ == expected, "device " + std::to_string(part_.device) + "'s chunk at " + std::to_string(pos_) + " (" +
                            std::to_string(C_) + " rows) appended " + std::to_string(n_) + " launches, not the " +
                            std::to_string(expected) + " runtime::qwen4exp::prefill_device_launches gives");
  }

  void pp_layer(uint32_t l) { layer(l); }
  void keep_moe_output() { keep_moe_output_ = true; }

  // a tensor-parallel card's chunk a unit at a time (prefill_pair_tp): tp_begin, then for each
  // unit u < 2 x layers tp_unit(u) - its body, ending in this card's copy and sent(rank, u) (a QSA mixer under the
  // indexer's row split stops after the attention prep: tp_rest, once the peer's selection rows' copy is appended,
  // runs the rest) - and, once the peer's unit u is appended too, tp_wait() (the wait for sent(1 - rank, u)); tp_end
  // checks the launch count.
  void tp_begin() {
    check();
    ring_begin();
    // the split: this card's rows only (the peer's x rows land here from its first gated residual on)
    launch(kc_(kq::pf_embed_variant(sh()), "pf_embed_gather"), 1, mine_, 1,
           {PtrArg(ids_ + r0_), PtrArg(tp_->embed), PtrArg(xo_()), arg_val(mine_)});
    src_ = HcSrc::Embed;
  }
  void tp_unit(uint32_t u) {
    const uint32_t l = u / 2;
    const loader::Q4Layer& L = part_.layer(l);
    if (u % 2 == 0) {   // the mixer: [the PLE prologue], the attn side's gated residual, GDN or QSA, out / o_proj
      require(L.hc_attn && L.hc_mlp && loaded_mlp(L), "layer " + std::to_string(l) + " is not fully loaded");
      if (l == d_.ple_layer) ple(L);
      hc(*L.hc_attn);
      if (tapped() && kq::taps_at_read(sh()) && l > 0) tap(l - 1);   // layer l - 1's tap: this read
      if (d_.is_qsa(l))
        qsa(l, L);
      else
        gdn(l, L);
    } else {   // the MLP side's gated residual and the MoE (or a dense model's MLP)
      hc(*L.hc_mlp);
      ffn(l, L);
      pending_layer_ = int(l);
    }
  }
  // The gated residuals split by rows (rsplit_; prefill_pair_tp): unit u in three stages. tp_pre: at the PLE layer this
  // card's fold of its rows, then those residual rows to the peer. tp_hc: [the wait for the peer's residual rows, the
  // PLE block over every row,] the gated residual over this card's rows, then their x to the peer. tp_block: the wait
  // for the peer's x rows, then the mixer or the MoE over every row (its crossing: the peer's rows of the partial).
  void tp_pre(uint32_t u) {
    if (u % 2 || u / 2 != d_.ple_layer) return;
    if (src_ != HcSrc::None) {
      require(src_ == moe_src(), "the PLE prologue follows a MoE block");
      combine(src_, false, nullptr);   // _S2_NN over this card's rows
      src_ = HcSrc::None;
    }
    const size_t at = size_t(r0_) * d_.hc_n() * 2;
    send_rows(Ho_(), static_cast<uint8_t*>(tp_->peer_H) + at, tp_->host ? static_cast<uint8_t*>(tp_->stage_H) + at : nullptr,
              size_t(mine_) * d_.hc_n() * 2, 12, u);
  }
  void tp_hc(uint32_t u) {
    const uint32_t l = u / 2;
    const loader::Q4Layer& L = part_.layer(l);
    if (u % 2 == 0) {
      require(L.hc_attn && L.hc_mlp && L.router && ((L.gate_up && L.down) || L.expert_row) && L.shared,
              "layer " + std::to_string(l) + " is not fully loaded");
      if (l == d_.ple_layer) {
        const size_t at = size_t(peer_r0()) * d_.hc_n() * 2;
        pull(static_cast<uint8_t*>(H_()) + at, static_cast<const uint8_t*>(tp_->peer_stage_H) + at,
             size_t(peer_rows()) * d_.hc_n() * 2, row_ev(14 + 1 - tp_->rank, u));
        ple(L);
      }
      hc(*L.hc_attn);
      // layer l - 1's tap: this read, this card's rows (the taps lie on card 1's own rows under the split)
      if (tapped() && kq::taps_at_read(sh()) && l > 0) tap(l - 1);
    } else {
      hc(*L.hc_mlp);
    }
    const size_t at = size_t(r0_) * d_.hidden * 2;
    send_rows(xo_(), static_cast<uint8_t*>(tp_->peer_x) + at, tp_->host ? static_cast<uint8_t*>(tp_->stage_x) + at : nullptr,
              size_t(mine_) * d_.hidden * 2, 8, u);
  }
  void tp_block(uint32_t u) {
    const uint32_t l = u / 2;
    const loader::Q4Layer& L = part_.layer(l);
    const size_t at = size_t(peer_r0()) * d_.hidden * 2;
    pull(static_cast<uint8_t*>(x_()) + at, static_cast<const uint8_t*>(tp_->peer_stage_x) + at,
         size_t(peer_rows()) * d_.hidden * 2, row_ev(10 + 1 - tp_->rank, u));
    if (u % 2 == 0) {
      if (d_.is_qsa(l))
        qsa(l, L);
      else
        gdn(l, L);
    } else {
      moe(l, L);
      pending_layer_ = int(l);
    }
  }
  // Rows of this chunk to the peer: ready (row + rank) after this card's work so far, the copy on the copy-engine list,
  // sent (row + 2 + rank) - the peer waits for that (row_ev(row + 2 + rank, u)).
  // `stage`: the host route's own stage at the same offset (null off that route): the copy goes there instead.
  void send_rows(const void* src, void* dst, void* stage, size_t bytes, uint32_t row, uint32_t u) {
    if (tp_->host) dst = stage;
    const uint32_t r = tp_->rank;
    ze_event_handle_t sent = row_ev(row + 2 + r, u);
    if (tp_->bcs) {
      ze_event_handle_t ready = row_ev(row + r, u);
      cx_.signal(ready);
      ZE_CHECK(zeCommandListAppendMemoryCopy(tp_->bcs, dst, src, bytes, sent, 1, &ready));
      ring_feed();
    } else {
      cx_.copy(dst, src, bytes);
      cx_.signal(sent);
    }
  }
  ze_event_handle_t row_ev(uint32_t row, uint32_t u) const { return tp_->ev->handle(tp_->ev_off + row * tp_->units + u); }
  // The row split's second part (prefill_pair_tp, after both cards' tp_unit(u)): the wait for the peer's selection
  // rows, then the unit's attention and o_proj. Nothing when the unit was not a split QSA mixer.
  void tp_rest() {
    if (!attend_) return;
    attend_ = false;
    const uint32_t l = unit_ / 2;
    const size_t lrow = size_t(kListRow) * 4, at = size_t(peer_r0()) * lrow;
    pull(static_cast<uint8_t*>(lists_(d_.qsa_before(l))) + at, static_cast<const uint8_t*>(tp_->peer_stage_lists) + at,
         size_t(peer_rows()) * lrow, lists_ev(4 + 1 - tp_->rank));
    attend(l);
  }
  void tp_wait() {
    const uint32_t u = unit_ - 1, r = tp_->rank;
    // the bytes the peer's cross() sent: its slice (1 - r), at this card's rows
    const size_t e = halves_[u] ? 2 : 4, off = (size_t(1 - r) * R_ + (rsplit_ ? r0_ : 0)) * d_.hidden * e;
    pull(reinterpret_cast<uint8_t*>(tp_->fold[u & 1u]) + off,
         reinterpret_cast<const uint8_t*>(tp_->peer_stage_fold[u & 1u]) + off, size_t(rsplit_ ? mine_ : C_) * d_.hidden * e,
         sent(1 - r, u));
    fold_ = tp_->fold[u & 1u];
  }
  void tp_end() {
    if (mtp_) mtp_pass();   // the head's pass on its card, after the last unit's crossing landed
    if (!runs_.empty()) return;
    const size_t want =
        prefill_device_launches(c_, model::Q4Placement::one(c_), 0, pos_, C_, false, false, false) + w4a8_launches() +
        (mtp_ ? mtp_prefill_launches(d_, pos_, C_) : 0) + taps_here() - resident_launches();
    require(unit_ == tp_->units && n_ == want, "card " + std::to_string(tp_->rank) + "'s chunk at " +
                                                   std::to_string(pos_) + " appended " + std::to_string(n_) +
                                                   " launches, not the " + std::to_string(want) + " it plans");
  }

 private:
  // a tp card's W4A8 gate||up (tp_pf_moe_w4a8): its quantiser and int8 gather beside the gather and gate||up the plan
  // counts, each MoE layer
  bool w4a8() const { return tp_ && tp_pf_moe_w4a8(d_, C_); }
  size_t w4a8_launches() const { return w4a8() ? size_t(2) * (part_.end - part_.first) : 0; }
  // the slab launches the slabs made at load (the mixers', the hyper-connections') take out of the planned count
  size_t resident_launches() const {
    return (part_.mixer_slab ? mixer_slab_plan(c_, part_.first, part_.end).launches : 0) +
           (hc_resident() ? hc_slab_plan(c_, part_.first, part_.end).launches : 0);
  }
  // the layer walk's gated residuals read the slabs made at load: where they exist, on the up-mix GEMM's path
  bool hc_resident() const { return part_.hc_slab && (rows_ > prefill::kPfSmallMaxRows || rsplit_); }
  void check() {
    require(C_ > 0 && C_ <= R_, "C = " + std::to_string(C_) + " is outside (0, the scratch's " + std::to_string(R_) + " rows]");
    require(!runs_.empty() || size_t(pos_) + C_ <= b().max_len, "pos + C exceeds max_len");   // a pass: each run's
    // The descriptor's shape set (shapes_of matched its widths) and what every set's binaries bake besides.
    require(kq::shapes_of(d_) != nullptr, d_.name + "'s widths are no built shape set (kernels::qwen4exp::kShapeSets)");
    require(d_.head_dim == kq::kHd && d_.gdn_head == kq::kGdnHd &&
                d_.rope_dims == kq::kRopeDims && d_.conv_taps == kq::kConvTaps,
            "the descriptor is not its shape set's (" + d_.name + "); the kernels bake it");
    require(&s_.desc == &c_ || s_.desc.layers == d_.layers, "the prefill scratch was sized for another descriptor");
    require(s_.max_len == b().max_len, "the prefill scratch's score rows were sized for another max_len");
    if (tp_) {   // the card's buffers are one card's placement at the card's shapes
      if (halves_.size() != tp_->units) halves_.assign(tp_->units, 0);
      require(!tp_->host || (tp_->stage_fold[0] && tp_->stage_fold[1] && tp_->peer_stage_fold[0] &&
                             tp_->peer_stage_fold[1] && tp_->stage_lists && tp_->peer_stage_lists && tp_->stage_x &&
                             tp_->peer_stage_x && tp_->stage_H && tp_->peer_stage_H),
              "a host-route chunk without its stages");
      require(m_.placement.tp && &b().desc == &c_ && part_.first == 0 && part_.end == d_.layers &&
                  (b().holds_ple() || !d_.has_ple()),
              "a tensor-parallel chunk without the tp placement, the card's buffers or every layer's half");
      require(tp_->embed && (tp_->ple_ptrs || !d_.has_ple()) && tp_->fold[0] && tp_->fold[1] && tp_->peer_fold[0] && tp_->peer_fold[1] &&
                  tp_->yf && tp_->ev && tp_->units == 2 * d_.layers && tp_->ev->size() >= 2 * tp_->units,
              "a tensor-parallel chunk without its embedding, n-gram table, fold slots, down rows or events");
      require(!injected_ && !two_ && d_.forms.shared == model::Q4Form::Int4,
              "a tensor-parallel chunk runs the int4 shared expert and no injected selection");
      if (split_)
        require(tp_->rctl && tp_->peer_lists && tp_->ev->size() >= tp_->ev_off + 8 * tp_->units,
                "a tensor-parallel chunk without its row Control, the peer's selection rows or their events");
      if (rsplit_)
        require(tp_rsplit_rows(C_) && tp_->x && tp_->peer_x && tp_->peer_H && !mtp_ &&
                    (!taps_ || taps_->r0 >= tp_rows_cut(C_)) &&
                    s_.y.size() >= size_t(C_) * d_.ple_e() * 2 && tp_->ev->size() >= tp_->ev_off + 16 * tp_->units,
                "the gated residuals split by rows on a chunk without whole halves, its x rows, the peer's rows or the "
                "events, or beside the head's pass or drafter taps before the cut");
    } else {
      require(part_.device == b().device && part_.first == b().placement.first(b().device) &&
                  part_.end == b().placement.end(b().device),
              "the loaded part and the buffers are not the same device's");
      if (part_.device == 0) require(bool(part_.embed), "device 0 holds no embedding");
      if (b().holds_ple())
        require(m_.ple_device == part_.device && m_.ple.ptrs, "the PLE layer's device holds no pointer table");
    }
    require(R_ <= s_.rows, "the walk's rows exceed the scratch's");
    const PrefillSizes ps = prefill_sizes(c_, b().max_len, s_.rows);
    require(s_.partials.size() == ps.partials && s_.xg.size() == ps.xg && s_.w.size() == ps.w &&
                s_.routes.size() == ps.routes && s_.lists.size() == ps.lists && s_.scores.size() == ps.scores &&
                s_.slab.size() == ps.slab && s_.gdn.size() == ps.gdn,
            "the prefill scratch is not runtime::qwen4exp::prefill_sizes'");
    require(ps.hdr == size_t(kq::pf_hdr::words()) * 4, "the sort's header width moved");
    if (injected_) require(injected_->size() >= pf_injected_bytes(d_, R_), "the injected selection rows are short");
    if (mtp_) {   // the head's pass (the last device)
      require(tp_ ? part_.mtp != nullptr : part_.device + 1 == b().placement.devices,
              "the MTP head's prefill pass off the last device (tp: off the head's card)");
      require(part_.mtp && part_.mtp_fc && part_.rope && mtp_->bufs && mtp_->R && mtp_->embed && mtp_->hctl,
              "the MTP head's prefill pass without the head, its fc block, the RoPE table or its buffers");
      require(mtp_->R->size() >= mtp_prefill_R_bytes(d_, R_), "the head's R rows are shorter than [rows + 1][10240]");
      require(s_.xg.size() >= size_t(R_) * (d_.hc_n() + d_.hidden) * 2 &&
                  s_.o.size() >= size_t(R_) * d_.hidden * 4 && s_.partials.size() >= size_t(R_) * d_.hc * d_.hidden * 4,
              "the prefill scratch does not hold the head's fusion rows (xh / xe in xg, fe in o, fh in partials)");
    }
  }

  // The descriptor's shape set: every binary's name (check() refuses a descriptor of none).
  const kq::Q4Shapes& sh() const { return kq::shapes(d_); }
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, std::initializer_list<prefill::KernelArg> args) {
    cx_.launch(k, gx, gy, gz, args);
    ++n_;
  }
  const void* ctrl() const { return ctrl_; }   // the device's Control, or the head's for its pass
  // A binary that reads or writes the KV: with several requests its paged twin (kernels::kv_paged), the request's page
  // table set as argument `pages_at` - its last - before launch() sets the others (a launch captures them all).
  l0::Kernel& kv_kernel(const std::string& v, const char* entry, uint32_t pages_at) {
    if (!b().pages) return kc_(v, entry);
    l0::Kernel& k = kc_(kernels::kv_paged(v), entry);
    k.arg_ptr(pages_at, b().pages);
    return k;
  }
  // The int8 prompt pass over the int8 cache scores a QSA layer's rows in int8 when the chunk has no dense rows (their
  // flash reads the bf16 q): Qwen3.8's KV8_I8S
  bool i8s() const { return d_.pf_int8 && d_.kv8 && dense_ == 0; }

  // One linear over the chunk: per slab the slab kernel then pf_gemm_T0 [C][K] x slab [K][ns] into out + n0 at pitch
  // ld - slabs of 1024 and one zero-padded tail (pf_slab_width).
  //   int4 (layout 0): pf_dequant_slab(w, scales, slab, n0)            whole slabs, grid (1024 / 16, K / 64)
  //                    pf_int4_slab_dequant(w, scales, slab, n0, ns)     with a tail, grid (ns / 16, K / 64)
  //   bf16 (tiled):    kol_pf_bf16_slab(w, slab, n0, ns)               grid (ns / 16, K / 8)
  // `bf16_out`: out holds bf16 (rne of each fp32 sum, ld in bf16 elements) - pf_gemm_T0_B16, rows_ above
  // kPfSmallMaxRows only (gemm_l0's bf16 C). `hc8`: the bf16 arm's slab from a hyper-connection block's
  // int8 form (q4_hc_slab_i8: the bf16 slab's arguments and grid). `slab_kernel`: another slab kernel with the bf16
  // slab's arguments and grid (the up-mix's q4_hc_up_slab_i8).
  void slabs(bool int4, const void* w, const void* scales, uint32_t K, uint32_t N, const void* x, void* out, uint32_t ld,
             bool bf16_out = false, bool hc8 = false, l0::Kernel* slab_kernel = nullptr,
             const uint16_t* resident = nullptr) {
    require(K % 64 == 0 && N % 16 == 0, "a linear is not whole k-groups / tiles");
    require(s_.slab.size() >= size_t(K) * pf_slab_width(N, 0) * 2, "the slab buffer is smaller than [K][slab]");
    require(ld >= pf_ld(N), "the output pitch does not hold the padded columns");
    const bool tail = kq::pf_int4_slab_tail(N);
    l0::Kernel* sk = resident ? nullptr : slab_kernel ? slab_kernel
                   : int4 ? &kc_(kq::pf_int4_slab_variant(K, N, wide_), tail ? "pf_int4_slab_dequant" : "pf_dequant_slab")
                   : hc8  ? &kc_(kq::pf_hc_slab_variant(sh()), "q4_hc_slab_i8")
                          : &kc_(kq::pf_bf16_slab_variant(K, N), "kol_pf_bf16_slab");
    for (uint32_t n0 = 0; n0 < N;) {
      const uint32_t ns = pf_slab_width(N, n0);
      if (sk) {
        if (int4 && tail)
          launch(*sk, ns / 16, K / 64, 1, {PtrArg(w), PtrArg(scales), PtrArg(s_.slab.ptr()), arg_val(n0), arg_val(ns)});
        else if (int4)
          launch(*sk, ns / 16, K / 64, 1, {PtrArg(w), PtrArg(scales), PtrArg(s_.slab.ptr()), arg_val(n0)});
        else
          launch(*sk, ns / 16, K / 8, 1, {PtrArg(w), PtrArg(s_.slab.ptr()), arg_val(n0), arg_val(ns)});
        prefill::profile_wait(cx_, Phase::kSlabDequant);
      }
      // a chunk wider than 2048 rows numbers the GEMM's work-groups N-fastest (pf_gemm_T0_R: the same tiles and
      // DPAS chain) - past one wave a slab, the plain order reads each row block of x once a wave, not once a slab
      const prefill::GemmBatch gb{rows_, K, ns, 1, K, ns, ld, 0, 0, 0};
      float* c = bf16_out ? reinterpret_cast<float*>(static_cast<uint16_t*>(out) + n0) : static_cast<float*>(out) + n0;
      const uint16_t* b = resident ? resident + size_t(n0) * K : s_.slab.as<uint16_t>();
      prefill::gemm_l0(cx_, kc_, gb, static_cast<const uint16_t*>(x), b, c, false, wide_, bf16_out);
      ++n_;
      prefill::profile_wait(cx_, Phase::kSlabGemm);
      n0 += ns;
    }
  }
  // MoE-model prefill a bf16 tiled [N][K] weight (the router, a||b) by pf_gemm_T0 - pf_route_slab
  // re-lays it into the slab buffer, then rows_ rows of x at pitch pf_route_slab_pitch(N) into out. Judged, not
  // bitwise: the sums are DPAS's, not the GEMV's order.
  void tiled_gemm(const loader::DeviceWeight& w, float* out) {
    const uint32_t N = w.shape.N, K = w.shape.K;
    require(w.kind == model::WeightKind::Bf16 && s_.slab.size() >= size_t(K) * kernels::pf_route_slab_pitch(N) * 2,
            "a tiled GEMM's weight is not bf16 or does not fit the slab buffer");
    prefill::route_slab(cx_, kc_, w.mem.ptr(), N, K, s_.slab.as<uint16_t>());
    ++n_;
    prefill::tiled_gemm(cx_, kc_, s_.slab.as<uint16_t>(), N, K, static_cast<const uint16_t*>(x_()), rows_, out);
    ++n_;
  }
  void linear(const loader::DeviceWeight& w, const void* x, void* out, uint32_t ld, bool bf16_out = false) {
    const bool i4 = w.kind == model::WeightKind::Int4;
    require(i4 ? (w.shape.layout == 0 && bool(w.scales)) : w.kind == model::WeightKind::Bf16,
            "a Qwen3.8-Flash-Next dense linear is int4 GPTQ layout 0 with its scales, or bf16 tiled");
    require(i4 == (d_.forms.dense == model::Q4Form::Int4), "the linear's form is not the descriptor's dense arm");
    if (s_.i8 && i4)
      int8_linear(w, x, out, ld, bf16_out);
    else {
      const auto cached = part_.mixer_weights.find(&w);
      slabs(i4, w.mem.ptr(), i4 ? w.scales->ptr() : nullptr, w.shape.K, w.shape.N, x, out, ld, bf16_out, false, nullptr,
            cached == part_.mixer_weights.end() ? nullptr : static_cast<const uint16_t*>(cached->second));
    }
  }
  // desc.pf_int8: the rotated h8 walk (runtime/prefill/int8.cc's kernels and scales) at this
  // walk's slabs - pf_quant_had rotates and quantises the chunk's rows (pad256 of them; K zero-extended to whole 1024
  // blocks), then per slab pf_requant_rot the rotated int8 columns into the w8 slab (or the slab made at load:
  // prepare_mixer_slabs) and pf_gemm_i8 (_B16: bf16 out, the _B16 GEMM's contract) into out + n0 at pitch ld.
  void int8_linear(const loader::DeviceWeight& w, const void* x, void* out, uint32_t ld, bool bf16_out) {
    prefill::Int8State& q = *s_.i8;
    const model::GemvShape& sh = w.shape;
    const auto cached = part_.mixer_weights.find(&w);
    const auto* resident = cached == part_.mixer_weights.end() ? nullptr : static_cast<const uint8_t*>(cached->second);
    const uint32_t Mp = pf_pad256(rows_), Kq = int8_padded_k(sh.K);
    require(Mp <= R_ && Kq <= q.max_k() && q.chunk_cap() >= R_, "an int8 linear outside the int8 walk's rows or K");
    const std::pair<l0::Mem, l0::Mem>& sc = q.scales(cx_, kc_, w);   // prepare_pf_int8's
    l0::Kernel& quant = kc_(kernels::pf_quant_had_variant(sh.K), "pf_quant_had");
    l0::Kernel& requant = kc_(kernels::pf_requant_rot_variant(0, sh.K != Kq), "pf_requant_rot");
    l0::Kernel& gemm = kc_(bf16_out ? std::string("pf_gemm_i8_B16") : kernels::pf_gemm_i8_variant(false), "pf_gemm_i8");
    launch(quant, Mp, 1, 1,
           {PtrArg(x), PtrArg(q.signs_f32(Kq).ptr()), PtrArg(q.xq().ptr()), PtrArg(q.xs().ptr()), arg_val(sh.K)});
    prefill::profile_wait(cx_, Phase::kI8Quant);
    const float* ws = sc.first.as<float>();
    for (uint32_t n0 = 0; n0 < sh.N;) {
      const uint32_t ns = pf_slab_width(sh.N, n0);
      require(n0 + ns <= sh.N, "an int8 linear's last slab is padded");
      const void* w8 = resident ? static_cast<const void*>(resident + size_t(Kq) * n0) : q.w8_slab().ptr();
      if (!resident) {
        launch(requant, ns / 16, Kq / 1024, 1,   // one work-group a 1024-k rotation block
               {PtrArg(w.mem.ptr()), PtrArg(w.scales->ptr()), PtrArg(q.sign_bits(Kq).ptr()), PtrArg(sc.second.ptr()),
                PtrArg(q.w8_slab().ptr()), arg_val(n0), arg_val(sh.N), arg_val(sh.K), arg_val(ns)});
        prefill::profile_wait(cx_, Phase::kI8Requant);
      }
      void* c = bf16_out ? static_cast<void*>(static_cast<uint16_t*>(out) + n0) : static_cast<void*>(static_cast<float*>(out) + n0);
      launch(gemm, Mp / 256, ns / kernels::kPfGemmI8WgN, 1,
             {PtrArg(q.xq().ptr()), PtrArg(q.xs().ptr()), PtrArg(w8), PtrArg(ws + n0), PtrArg(c),
              arg_val(Mp), arg_val(Kq), arg_val(ns), arg_val(Kq / 2), arg_val(ns), arg_val(ld)});
      prefill::profile_wait(cx_, Phase::kI8Gemm);
      n0 += ns;
    }
  }

  // q4_hc_combine_norm(ctrl, H, src, inj, norm_w, xn) at M = the scratch's rows, grid (4, C): folds what is pending, then (norm)
  // the grouped norm with `w`. Under the row split this card's rows: H, the fold, inj and x from r0_, xn from row 0.
  // `rs`: the _RS form, each row's four rstd in xn's place (kq::pf_hc_norm_load: the GEMMs normalise H as they load)
  void combine(HcSrc src, bool norm, const float* w, bool rs = false) {
    const void* sp = H_();   // _X reads nothing
    if (src == HcSrc::Embed) sp = xo_();
    // S 1 (slices_: the partials, or a dense pp pair's own rows), or tp's two (each slice at the walk's pitch R_:
    // offset by the first row; the MoE's bf16, the mixers' and a dense MLP's fp32)
    if (src == HcSrc::Slices) sp = tp_ ? static_cast<const void*>(fold_ + size_t(r0_) * d_.hidden) : slices_;
    if (src == HcSrc::Halves) sp = reinterpret_cast<const uint16_t*>(fold_) + size_t(r0_) * d_.hidden;
    if (src == HcSrc::Y) sp = y_slices_ ? slices_ : y_();
    const std::string v = (tp_ && (src == HcSrc::Slices || src == HcSrc::Halves)
                               ? kq::tp_pf_fold_variant(norm, R_, src == HcSrc::Halves, sh())
                               : kq::pf_hc_combine_norm_variant(src, norm, R_, sh())) +
                          (rs ? "_RS" : "");
    if (moe_route_) {
      const std::string v = kq::pf_hc_combine_norm_variant(src, norm, R_, sh()) + "_MOE" + (rs ? "_RS" : "");
      launch(kc_(v, "q4_hc_combine_norm"), 1, rows_, 1,
             {PtrArg(ctrl()), PtrArg(Ho_()), PtrArg(s_.xg.ptr()), PtrArg(injo_()), PtrArg(w), PtrArg(s_.xn.ptr()),
              PtrArg(moe_route_), PtrArg(s_.hdr.ptr()), PtrArg(s_.pair_row.ptr())});
      moe_route_ = nullptr;
    } else {
      launch(kc_(v, "q4_hc_combine_norm"), d_.hc, rsplit_ ? mine_ : rows_, 1,
             {PtrArg(ctrl()), PtrArg(Ho_()), PtrArg(sp), PtrArg(injo_()),
              PtrArg(w ? static_cast<const void*>(w) : s_.partials.ptr()), PtrArg(s_.xn.ptr())});
    }
    prefill::profile_wait(cx_, Phase::kNorm);
    // layer pending_layer_'s output is H now (under tp the MoE's partials arrive as the fold)
    if ((src == HcSrc::Y || tp_ || (src == HcSrc::Slices && d_.dense())) && pending_layer_ >= 0) {
      if (tapped() && !kq::taps_at_read(sh())) tap(uint32_t(pending_layer_));
      pending_layer_ = -1;
    }
  }
  // The drafter's tap of layer l (Q4PfTaps), when it is one of its layers: tap_mean(H, out, rows, stride) - grid
  // (hidden / 256, C - r0); read at the next layer's attention input (kq::taps_at_read), layer l + 1's x rows copied.
  // A pass: each run's taps (Q4PfRun::taps) over its own rows of the pass.
  void tap(uint32_t l) {
    if (runs_.empty()) return tap_rows(*taps_, l, 0, C_);
    for (const Q4PfRun& r : runs_)
      if (r.taps) tap_rows(*r.taps, l, r.row0, r.C);
  }
  void tap_rows(const Q4PfTaps& tp, uint32_t l, uint32_t row0, uint32_t C) {
    const std::vector<uint32_t>& t = *tp.layers;
    const auto it = std::find(t.begin(), t.end(), l);
    if (it == t.end() || tp.r0 >= C) return;
    const bool read = kq::taps_at_read(sh());
    const size_t r = size_t(row0) + tp.r0;
    launch(kc_(kq::tap_mean_variant(sh(), read ? 1 : 0), "tap_mean"), d_.hidden / kq::kTapMeanWg, C - tp.r0, 1,
           {PtrArg(read ? static_cast<const uint8_t*>(x_()) + r * d_.hidden * 2
                        : static_cast<const uint8_t*>(H_()) + r * d_.hc_n() * 2),
            PtrArg(static_cast<uint8_t*>(tp.dst) + size_t(it - t.begin()) * d_.hidden * 2), arg_val(C - tp.r0),
            arg_val(tp.stride)});
  }
  // the drafter's taps of the chunk, or of some run of the pass
  bool tapped() const {
    if (runs_.empty()) return taps_ != nullptr;
    for (const Q4PfRun& r : runs_)
      if (r.taps) return true;
    return false;
  }
  // the taps this device's chunk launches (the layers it holds whose output a combine here materialises)
  size_t taps_here() const {
    if (!taps_ || taps_->r0 >= C_) return 0;
    const bool read = kq::taps_at_read(sh());
    size_t n = 0;
    for (uint32_t l : *taps_->layers)
      n += read ? l + 1 >= part_.first && l + 1 < part_.end : l >= part_.first && l < part_.end && l + 1 < d_.layers;
    return n;
  }
  // A gated residual: combine_norm -> xn; the down||inject slab + pf_gemm -> down_f32 (pitch 512); then the up-mix:
  // `gemm` (the chunk's walk) on the matrix engine - q4_hc_up_act (ctrl, down_f32, a, inj) grid (C) -> the 640 bf16
  // activations in h and inj, the up linear's hi||lo slabs (q4_hc_up_slab_i8, K 640) + pf_gemm -> fp32 sums
  // [C][10240] in xg (h and xg are idle between the MoE blocks), q4_hc_up_fin (ctrl, xg, xn, x) grid (2560 / 64, C)
  // -> x; else (the head's pass) q4_hc_up_mix _D512 _R (ctrl, down_f32, up, xn, x, inj), grid (2560 / kPfHcUpCols,
  // C / kPfHcUpRows) -> x and inj.
  void hc(const l0::Mem& block, bool gemm = true) {
    const loader::Q4HcOffsets o = loader::q4_hc_offsets(d_, true);
    require(o.down_n == d_.hc_down_rows(), "the HC down||inject tiles are not {hc x hidden, the down rows}");
    const float* nw = reinterpret_cast<const float*>(at(block, o.norm));
    // the norm folded into the down's and the fin's loads (kq::pf_hc_norm_load): on the tail form's rows, where the
    // GEMMs' padded rows of H stay inside its R_ rows
    const uint32_t mine = rsplit_ ? mine_ : rows_;
    const bool na = gemm && kq::pf_hc_norm_load(sh()) && mine > prefill::kPfSmallMaxRows &&
                    size_t(ro_) + r0_ + pf_pad256(mine) <= R_;
    combine(src_, true, nw, na);
    src_ = HcSrc::None;
    // the row split: the down, the activations and the up-mix over this card's rows (xn, down_f32 and h from row 0)
    const struct Rows {
      uint32_t& r;
      const uint32_t was;
      ~Rows() { r = was; }
    } rows_back{rows_, rows_};
    if (rsplit_) rows_ = mine_;
    // the block's slabs made at load (prepare_hc_slabs) on the up-mix's GEMM path: no slab launch a step
    const uint16_t* res = nullptr;
    if (gemm && hc_resident()) {
      const auto it = part_.hc_slabs.find(&block);
      require(it != part_.hc_slabs.end(), "a layer's hyper-connection block has no resident slabs");
      res = it->second;
    }
    if (kq::pf_hc_down_tail(sh()) && rows_ > prefill::kPfSmallMaxRows) {
      // the down columns alone with the inject columns as the tail atom (kq::pf_hc_down_tail): the slab as above
      const uint32_t ns = pf_slab_width(o.down_n, 0), K = d_.hc_n(), M = (rows_ + 127) / 128 * 128;
      if (!res) {
        launch(kc_(kq::pf_hc_slab_variant(sh()), "q4_hc_slab_i8"), ns / 16, K / 8, 1,
               {PtrArg(at(block, o.down)), PtrArg(s_.slab.ptr()), arg_val(0u), arg_val(ns)});
        prefill::profile_wait(cx_, Phase::kSlabDequant);
      }
      const uint64_t z = 0;
      const void* b = res ? static_cast<const void*>(res) : s_.slab.ptr();
      if (na)
        launch(kc_(kq::pf_hc_na_variant(false, sh()), "pf_gemm"), M / kernels::kPfGemmTailM, d_.hc_low / 256, 1,
               {PtrArg(Ho_()), PtrArg(b), PtrArg(s_.down_f32.ptr()), arg_val(M), arg_val(K), arg_val(d_.hc_low),
                arg_val(K), arg_val(ns), arg_val(kq::kPfHcDownLd), arg_val(z), arg_val(z), arg_val(z),
                PtrArg(s_.xn.ptr()), PtrArg(nw)});
      else
        launch(kc_(kernels::pf_gemm_tail_variant(), "pf_gemm"), M / kernels::kPfGemmTailM, d_.hc_low / 256, 1,
               {PtrArg(s_.xn.ptr()), PtrArg(b), PtrArg(s_.down_f32.ptr()), arg_val(M), arg_val(K),
                arg_val(d_.hc_low), arg_val(K), arg_val(ns), arg_val(kq::kPfHcDownLd), arg_val(z), arg_val(z),
                arg_val(z)});
      prefill::profile_wait(cx_, Phase::kSlabGemm);
    } else {
      slabs(false, at(block, o.down), nullptr, d_.hc_n(), o.down_n, s_.xn.ptr(), s_.down_f32.ptr(), kq::kPfHcDownLd,
            false, true, nullptr, res);
    }
    if (gemm) {
      require(s_.h.size() >= size_t(R_) * 2 * d_.hc_low * 2 && s_.xg.size() >= size_t(R_) * d_.hc_n() * 4,
              "the prefill scratch does not hold the up-mix's activations (h) and sums (xg)");
      const std::string v = kq::pf_hc_up_gemm_variant(R_, sh());
      if (res && part_.hc_slabs_int8) {
        const uint32_t K = d_.hc_low, N = d_.hc_n(), M = pf_pad256(rows_);
        const auto* w = reinterpret_cast<const uint8_t*>(res + size_t(N) * (kq::kPfHcDownLd + 2 * K));
        launch(kc_(v, "q4_hc_up_act_i8"), rows_, 1, 1,
               {PtrArg(ctrl()), PtrArg(s_.down_f32.ptr()), PtrArg(s_.h.ptr()), PtrArg(s_.xg.ptr()), PtrArg(injo_())});
        prefill::profile_wait(cx_, Phase::kNorm);
        launch(kc_(kq::pf_hcfin_i8_variant(d_.hidden), "pf_gemm_i8"), M / kernels::kPfGemmHcFinM,
               N / prefill::kPfGemmTile, 1,
               {PtrArg(s_.h.ptr()), PtrArg(s_.xg.ptr()), PtrArg(w), PtrArg(w + size_t(N) * K), PtrArg(xo_()),
                arg_val(M), arg_val(K), arg_val(N), arg_val(K / 2), arg_val(N), arg_val(d_.hidden),
                PtrArg(na ? Ho_() : s_.xn.ptr()), PtrArg(part_.hc_sig->ptr()), PtrArg(s_.xn.ptr()),
                PtrArg(na ? nw : nullptr)});
        prefill::profile_wait(cx_, Phase::kSlabGemm);
        return;
      }
      launch(kc_(v, "q4_hc_up_act"), rows_, 1, 1,
             {PtrArg(ctrl()), PtrArg(s_.down_f32.ptr()), PtrArg(s_.h.ptr()), PtrArg(injo_())});
      prefill::profile_wait(cx_, Phase::kNorm);
      // pf_gemm's tile: the fin in its epilogue (HC_FIN), x straight out - under the row split at every half (whole
      // 256-row tiles: the chunk's launch count is the unsplit walk's)
      if (rows_ > prefill::kPfSmallMaxRows || rsplit_) {
        up_fin_gemm(at(block, o.up), v, res ? res + size_t(d_.hc_n()) * kq::kPfHcDownLd : nullptr, na ? nw : nullptr);
        return;
      }
      slabs(false, at(block, o.up), nullptr, 2 * d_.hc_low, d_.hc_n(), s_.h.ptr(), s_.xg.ptr(), d_.hc_n(), false, false,
            &kc_(v, "q4_hc_up_slab_i8"));
      launch(kc_(v, "q4_hc_up_fin"), d_.hidden / 64, rows_, 1,
             {PtrArg(ctrl()), PtrArg(s_.xg.ptr()), PtrArg(s_.xn.ptr()), PtrArg(xo_())});
      prefill::profile_wait(cx_, Phase::kNorm);
      return;
    }
    launch(kc_(kq::pf_hc_up_mix_variant(R_, true, sh()), "q4_hc_up_mix"), d_.hidden / kq::kPfHcUpCols,
           (rows_ + kq::kPfHcUpRows - 1) / kq::kPfHcUpRows, 1,
           {PtrArg(ctrl()), PtrArg(s_.down_f32.ptr()), PtrArg(at(block, o.up)), PtrArg(s_.xn.ptr()), PtrArg(xo_()),
            PtrArg(injo_())});
    prefill::profile_wait(cx_, Phase::kNorm);
  }

  // The up linear in one slab (K 640 x 10240 bf16, 13 MB: one launch each, the GEMM's work-groups a full wave and more
  // where 1024-column slabs gave ten launches of 1-2 waves): its hi||lo slab (q4_hc_up_slab_i8, the UP_COL order), then
  // pf_gemm_T0_HCFIN over the activations in h - x from xn, the gate from the part's table (hc_sig).
  // `resident`: the block's up slab made at load (no slab launch); `nw`: the block's norm weights with the norm folded
  // into the fin's load (H in xn's place, the combine's rstd in xn)
  void up_fin_gemm(const void* up, const std::string& v, const uint16_t* resident, const float* nw) {
    const uint32_t K = 2 * d_.hc_low, N = d_.hc_n();
    require(s_.slab.size() >= size_t(K) * N * 2, "the slab buffer does not hold the whole up linear");
    const uint32_t M = pf_pad256(rows_);
    if (!resident) {
      launch(kc_(v, "q4_hc_up_slab_i8"), N / 16, K / 8, 1,
             {PtrArg(up), PtrArg(s_.slab.ptr()), arg_val(uint32_t(0)), arg_val(N)});
      prefill::profile_wait(cx_, Phase::kSlabDequant);
    }
    const uint64_t z = 0;
    const void* b = resident ? static_cast<const void*>(resident) : s_.slab.ptr();
    if (nw)
      launch(kc_(kq::pf_hc_na_variant(true, sh()), "pf_gemm"), M / kernels::kPfGemmHcFinM, N / prefill::kPfGemmTile, 1,
             {PtrArg(s_.h.ptr()), PtrArg(b), PtrArg(xo_()), arg_val(M), arg_val(K), arg_val(N), arg_val(K), arg_val(N),
              arg_val(uint32_t(d_.hidden)), arg_val(z), arg_val(z), arg_val(z), PtrArg(Ho_()),
              PtrArg(part_.hc_sig->ptr()), PtrArg(s_.xn.ptr()), PtrArg(nw)});
    else
      launch(kc_(kq::pf_hcfin_variant(wide_, sh()), "pf_gemm"), M / kernels::kPfGemmHcFinM, N / prefill::kPfGemmTile, 1,
             {PtrArg(s_.h.ptr()), PtrArg(b), PtrArg(xo_()), arg_val(M), arg_val(K), arg_val(N), arg_val(K), arg_val(N),
              arg_val(uint32_t(d_.hidden)), arg_val(z), arg_val(z), arg_val(z), PtrArg(s_.xn.ptr()),
              PtrArg(part_.hc_sig->ptr())});
    prefill::profile_wait(cx_, Phase::kSlabGemm);
  }

  void layer(uint32_t l) {
    const loader::Q4Layer& L = part_.layer(l);
    require(L.hc_attn && L.hc_mlp && loaded_mlp(L), "layer " + std::to_string(l) + " is not fully loaded");
    if (l == d_.ple_layer) ple(L);
    hc(*L.hc_attn);
    if (tapped() && kq::taps_at_read(sh()) && l > 0) tap(l - 1);   // layer l - 1's tap: this read
    if (d_.is_qsa(l))
      qsa(l, L);
    else
      gdn(l, L);
    hc(*L.hc_mlp);
    ffn(l, L);
    pending_layer_ = int(l);
  }
  bool loaded_mlp(const loader::Q4Layer& L) const {
    return d_.dense() ? L.mlp_gate_up && L.mlp_down : L.router && ((L.gate_up && L.down) || L.expert_row) && L.shared;
  }
  void ffn(uint32_t l, const loader::Q4Layer& L) {
    if (d_.dense())
      mlp(L);
    else
      moe(l, L);
  }

  // A dense layer's MLP - Qwen3.8-27B's prefill pair (runtime/prefill/linear_l0.cc linear_l0_silu, then linear_l0): per
  // 1024-column slab of gate||up the int4 dequant then pf_gemm_T0 with the SiLU epilogue straight into h (bf16 [C][I],
  // slab n0 its columns [n0 / 2, + 512)), then down by linear() into the partials (tp: this card's fold slice, then the
  // crossing) - the next combine folds them (_S1).
  void mlp(const loader::Q4Layer& L) {
    const loader::DeviceWeight& gu = *L.mlp_gate_up;
    const uint32_t K = gu.shape.K, N = gu.shape.N, I = N / 2;
    require(gu.kind == model::WeightKind::Int4 && gu.shape.layout == 0 && gu.scales && N % kPfSlab == 0 &&
                s_.h.size() >= size_t(R_) * I * 2,
            "the dense gate||up is not int4 layout 0 in whole slabs, or h does not hold [C][I]");
    require(s_.slab.size() >= size_t(K) * kPfSlab * 2, "the slab buffer is smaller than [K][1024]");
    l0::Kernel& sk = kc_(kq::pf_int4_slab_variant(K, N, wide_), "pf_dequant_slab");
    for (uint32_t n0 = 0; n0 < N; n0 += kPfSlab) {
      launch(sk, kPfSlab / 16, K / 64, 1, {PtrArg(gu.mem.ptr()), PtrArg(gu.scales->ptr()), PtrArg(s_.slab.ptr()), arg_val(n0)});
      prefill::profile_wait(cx_, Phase::kSlabDequant);
      const prefill::GemmBatch gb{rows_, K, kPfSlab, 1, K, kPfSlab, 0, 0, 0, 0};
      prefill::gemm_l0_silu(cx_, kc_, gb, static_cast<const uint16_t*>(x_()), s_.slab.as<uint16_t>(),
                            s_.h.as<uint16_t>() + n0 / 2, I, wide_);
      ++n_;
      prefill::profile_wait(cx_, Phase::kSlabGemm);
    }
    // the pp pair's first chunk keeps down's slice in its own rows: the second chunk's layer overwrites the partials
    // before the next combine reads them
    slices_ = own_ && !tp_ ? own_->y : row_out();
    linear(*L.mlp_down, s_.h.ptr(), slices_, pf_ld(d_.hidden));
    src_ = HcSrc::Slices;
    if (tp_) cross();
  }

  // The PLE layer's prologue: materialise H (unless it landed so), the gather from host USM over the chunk, the
  // key||value projections, then gate / conv / ring (q4_pf_ple.cl: a row's conv never reads a ring slot this chunk
  // overwrites). The gated / gn rows live in xg's first 2 x [rows][10240] (xg is free outside the MoE).
  // Under the row split the gather's e rows go to y (unused by tp) instead of x, whose peer rows the peer's next x copy
  // may already be writing.
  void* ple_e_() const { return rsplit_ ? s_.y.ptr() : x_(); }
  void ple(const loader::Q4Layer& L) {
    require(bool(L.ple), "the PLE layer holds no PLE block");
    if (src_ != HcSrc::None) {
      require(src_ == moe_src(), "the PLE prologue follows an MLP block");
      combine(src_, false, nullptr);   // _Y_NN (tp: _B2_NN; a dense model: _S1_NN, under tp _S2_NN)
    }
    run_each([&] { ple_rows(L); }, d_.ple_layer, true);
    src_ = HcSrc::None;
  }
  // the PLE prologue past the materialising combine, over the chunk's (a run's) rows
  void ple_rows(const loader::Q4Layer& L) {
    const bool bf16s = m_.ple.scale == loader::Q4PleScale::Bf16;
    require(!m_.ple.q.empty() || ple_stage_, "the n-gram table's q rows are on the drive but the chunk has no staged rows");
    // q4_ple_gather(ctrl, ids_ring, ptrs, consts, e, ids_out, ids) _PF, grid (16 heads, C): e into x; --n-gram-location ssd:
    // the staged form (+ the chunk's rows the engine read from the drive)
    l0::Kernel& pg = kc_(kq::pf_ple_gather_variant(bf16s, R_, ple_stage_ != nullptr, sh()), "q4_ple_gather");
    pg.indirect_host();   // the PLE table's host-USM ranges are reached through m_.ple.ptrs
    const void* ptrs = tp_ ? tp_->ple_ptrs : m_.ple.ptrs->ptr();
    if (ple_stage_)
      launch(pg, d_.ple_heads, C_, 1,
             {PtrArg(ctrl()), PtrArg(b().ple_ids_ring()), PtrArg(ptrs), PtrArg(b().ple_consts.ptr()), PtrArg(ple_e_()),
              PtrArg(s_.ple_ids.ptr()), PtrArg(ids_), PtrArg(ple_stage_)});
    else
      launch(pg, d_.ple_heads, C_, 1,
             {PtrArg(ctrl()), PtrArg(b().ple_ids_ring()), PtrArg(ptrs), PtrArg(b().ple_consts.ptr()), PtrArg(ple_e_()),
              PtrArg(s_.ple_ids.ptr()), PtrArg(ids_)});
    const loader::Q4PleOffsets o = loader::q4_ple_offsets(d_);
    require(o.norm_query == o.norm_key + size_t(d_.hc_n()) * 4 && o.norm_conv == o.norm_query + size_t(d_.hc_n()) * 4 &&
                o.conv == o.norm_conv + size_t(d_.hc_n()) * 4,
            "the PLE block's norms / taps are not contiguous after norm_key (q4_pf_ple.cl indexes them so)");
    slabs(false, at(*L.ple, o.kv), nullptr, d_.ple_e(), d_.ple_kv_n(), ple_e_(), s_.partials.ptr(), pf_ld(d_.ple_kv_n()));
    void* gated = s_.xg.ptr();
    void* gn = at(s_.xg, size_t(R_) * d_.hc_n() * 2);
    const void* pw = at(*L.ple, o.norm_key);
    const std::string v = kq::pf_ple_variant(R_, sh());
    // q4_pf_ple_gate(ctrl, kv, H, pw, gated, gn), grid (4 streams, C)
    launch(kc_(v, "q4_pf_ple_gate"), d_.hc, C_, 1,
           {PtrArg(ctrl()), PtrArg(s_.partials.ptr()), PtrArg(H_()), PtrArg(pw), PtrArg(gated), PtrArg(gn)});
    // q4_pf_ple_conv(ctrl, gated, gn, ring, pw, H), grid (10240 / 256, C)
    launch(kc_(v, "q4_pf_ple_conv"), d_.hc_n() / kq::kPfPleWg, C_, 1,
           {PtrArg(ctrl()), PtrArg(gated), PtrArg(gn), PtrArg(b().ple_conv_ring()), PtrArg(pw), PtrArg(H_())});
    // q4_pf_ple_ring(ctrl, gn, ids, ring, id_ring), grid (10240 / 256, 16)
    launch(kc_(v, "q4_pf_ple_ring"), d_.hc_n() / kq::kPfPleWg, kPleRing, 1,
           {PtrArg(ctrl()), PtrArg(gn), PtrArg(ids_), PtrArg(b().ple_conv_ring()), PtrArg(b().ple_ids_ring())});
    prefill::profile_wait(cx_, Phase::kNorm);
  }

  void gdn(uint32_t l, const loader::Q4Layer& L) {
    require(L.gdn_qkvz && L.gdn_ab && L.gdn_out && L.gdn_small, "GDN layer " + std::to_string(l) + " is not loaded");
    require(L.gdn_qkvz->shape.N == c_.qkvz_n(), "qkv||z is not the card's [16384] (tp: [8192])");
    require(L.gdn_ab->kind == model::WeightKind::Bf16 && L.gdn_ab->shape.N == model::Qwen4ExpDesc::kAbPaddedN &&
                L.gdn_ab->shape.K == d_.hidden,
            "a||b is not bf16 {2560, 128} (pf_ab_proj's tiles)");
    // A chunk past kPfSmallMaxRows rows (pf_gemm): the partials as the bf16 words gdn_chunk_q4's front and head round
    // them to (gdn.cc qkvz_bf16) - bitwise, half the bytes. Shorter chunks keep fp32 (pf_gemm_small).
    const bool zb = rows_ > prefill::kPfSmallMaxRows;
    linear(*L.gdn_qkvz, x_(), s_.partials.ptr(), pf_ld(c_.qkvz_n()), zb);
    // a||b by the dense GEMM, rows at pitch kPfAbPitch (256) read by pf_gdn_gate's _AB256 build
    tiled_gemm(*L.gdn_ab, s_.ab.as<float>());
    run_each([&] { gdn_rows(l, L, zb); }, l);
    mixer_out(*L.gdn_out);
  }
  // the GDN chain over the chunk's (a run's) rows of qkv||z (bf16 words: `zb`) and a||b, its gated head into attn_out
  void gdn_rows(uint32_t l, const loader::Q4Layer& L, bool zb) {
    const GdnScratchSizes g = gdn_scratch_sizes(R_);
    GdnChunkBuffers gb;
    gb.k_heads = c_.gdn_k_heads;
    gb.v_heads = c_.gdn_v_heads;
    gb.gate_silu = c_.gate_silu;
    gb.qkvz = run_rows(s_.partials, size_t(pf_ld(c_.qkvz_n())) * (zb ? 2 : 4));
    gb.qkvz_bf16 = zb;
    gb.ab = reinterpret_cast<const float*>(run_rows(s_.ab, size_t(kq::kPfAbPitch) * 4));
    gb.ab_pitch = kq::kPfAbPitch;
    gb.state = static_cast<float*>(b().gdn_state_layer(l));
    gb.ring = static_cast<uint16_t*>(b().conv_ring_layer(l));
    gb.small = L.gdn_small->ptr();
    gb.gated_norm_off = loader::q4_gdn_small(c_).gdn_off_gated_norm;
    gb.y = reinterpret_cast<uint16_t*>(run_rows(s_.attn_out, size_t(c_.gdn_z_n()) * 2));
    size_t off = 0;
    const auto carve = [&](size_t bytes) {
      void* p = at(s_.gdn, off);
      off += bytes;
      return p;
    };
    gb.xb = carve(g.xb);
    gb.seed = carve(g.seed);
    gb.g = carve(g.g);
    gb.beta = carve(g.beta);
    gb.A = carve(g.A);
    gb.A2 = carve(g.A2);
    gb.w = carve(g.w);
    gb.u = carve(g.u);
    gb.o = carve(g.o);
    require(off == g.total() && (R_ == s_.rows ? off == s_.gdn.size() : off <= s_.gdn.size()),
            "the GDN scratch is not gdn_scratch_sizes'");   // a kPfC-row walk on a wider scratch: its first bytes
    gdn_chunk_q4(cx_, kc_, gb, pos_, C_);
    n_ += gdn_chunk_q4_launches();
  }

  void qsa(uint32_t l, const loader::Q4Layer& L) {
    require(L.qsa_qkvg && L.qsa_idx && L.qsa_o && L.qsa_small, "QSA layer " + std::to_string(l) + " is not loaded");
    require(L.qsa_qkvg->shape.N == c_.qkvg_n() && L.qsa_idx->shape.N == d_.idx_n() &&
                L.qsa_idx->kind == model::WeightKind::Bf16,
            "QSA layer " + std::to_string(l) + "'s projections");
    require(bool(part_.rope), "a QSA layer on a device without the RoPE table");
    if (split_) {   // tp, the indexer split by rows: its copy rides beside q||gate||k||v; tp_rest attends
      indexer(l, L);
      qkv(l, L);
      attend_ = true;
      return;
    }
    if (runs_.empty()) {
      qkv(l, L);
      indexer(l, L);
      attend(l);
      return;
    }
    linear(*L.qsa_qkvg, x_(), s_.partials.ptr(), pf_ld(c_.qkvg_n()));
    idx_linear(L);
    run_each(
        [&] {
          prep(l, L);
          idx_rows(l, L);
          attend_rows(l);
        },
        l);
    attend_out(l);
  }
  // q||gate||k||v and the attention prep (q16, every row's K / V at its position).
  void qkv(uint32_t l, const loader::Q4Layer& L) {
    linear(*L.qsa_qkvg, x_(), s_.partials.ptr(), pf_ld(c_.qkvg_n()));
    prep(l, L);
  }
  // the attention prep over the chunk's (a run's) rows of q||gate||k||v
  void prep(uint32_t l, const loader::Q4Layer& L) {
    void* part = run_rows(s_.partials, size_t(pf_ld(c_.qkvg_n())) * 4);
    void* q16 = run_rows(s_.q16, size_t(c_.q_heads) * d_.head_dim * 2);
    // pf_attn_prep(ctrl, qkv_partials, fa_small, rope, attn_q, attn_gate, kv_k, kv_v) q16 - grid (24 + 2, C); the gate
    // is read by pf_attn_gate straight from the partials (no attn_gate write)
    // d_.kv8: kv8.cl's PF = 1 writer - q16 the ROTATED q, K / V rotated int8 + their scales
    const std::string prep_v =
        tp_ ? kq::tp_pf_attn_prep_variant(sh()) : kq::pf_attn_prep_q4_variant(sh());
    // the int8 pass over the int8 cache on a chunk without dense rows (i8s()): q as int8 + its scales (in ab: a||b's
    // rows are GDN's) for the sparse rows' int8 scores
    if (i8s())
      launch(kv_kernel(kq::kv8_variant(prep_v) + "_I8S", "attn_prep_kv8", 11), c_.q_heads + c_.kv_heads, C_, 1,
             {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
              PtrArg(q16), PtrArg(nullptr), PtrArg(b().k_layer(l)), PtrArg(b().v_layer(l)),
              PtrArg(b().k_scale_layer(l)), PtrArg(b().v_scale_layer(l)), PtrArg(s_.ab.ptr())});
    else if (d_.kv8)
      launch(kv_kernel(kq::kv8_variant(prep_v), "attn_prep_kv8", 10), c_.q_heads + c_.kv_heads, C_, 1,
             {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
              PtrArg(q16), PtrArg(nullptr), PtrArg(b().k_layer(l)), PtrArg(b().v_layer(l)),
              PtrArg(b().k_scale_layer(l)), PtrArg(b().v_scale_layer(l))});
    else
      launch(kv_kernel(prep_v, "pf_attn_prep", 8), c_.q_heads + c_.kv_heads, C_, 1,
             {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
              PtrArg(q16), PtrArg(nullptr), PtrArg(b().k_layer(l)), PtrArg(b().v_layer(l))});
    prefill::profile_wait(cx_, Phase::kAttnPrep);
  }
  // The indexer: its keys and queries of every row, then the scoring and the selection of the sparse rows - every row,
  // or (the row split) this card's under its row Control, whose selection rows then go to the peer.
  void indexer(uint32_t l, const loader::Q4Layer& L) {
    idx_linear(L);
    idx_rows(l, L);
  }
  void idx_linear(const loader::Q4Layer& L) {
    slabs(false, L.qsa_idx->mem.ptr(), nullptr, d_.hidden, d_.idx_n(), x_(), s_.idx_f32.ptr(), pf_ld(d_.idx_n()));
  }
  // the indexer past its linear over the chunk's (a run's) rows
  void idx_rows(uint32_t l, const loader::Q4Layer& L) {
    const uint32_t qi = d_.qsa_before(l);
    void* idx_f32 = run_rows(s_.idx_f32, size_t(pf_ld(d_.idx_n())) * 4);
    const std::string qv = kq::pf_qsa_variant(R_, false, sh());
    // q4_qsa_prep(ctrl, idx_f32, small, rope, idx_q, tail, idx_keys) _PF - grid (5, C)
    launch(kv_kernel(qv, "q4_qsa_prep", 7), d_.idx_heads + 1, C_, 1,
           {PtrArg(ctrl()), PtrArg(idx_f32), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
            PtrArg(idx_q_()), PtrArg(b().tail_layer(l)), PtrArg(b().idx_keys_layer(l))});
    // q4_qsa_ring(ctrl, idx_f32, tail) - grid (1, 8): the last min(8, C) raw keys, after every read of the ring
    launch(kc_(qv, "q4_qsa_ring"), 1, kIdxTail, 1, {PtrArg(ctrl()), PtrArg(idx_f32), PtrArg(b().tail_layer(l))});
    const uint32_t sparse = C_ - dense_;
    const uint32_t stride = b().max_len / d_.idx_compress;
    // the rows scored and selected here: every row, or (the row split) this card's
    const uint32_t cut = tp_rows_cut(C_), r0 = split_ && tp_->rank == 1 ? cut : 0,
                   n = !split_ ? C_ : tp_->rank == 1 ? C_ - cut : cut;
    const size_t lrow = size_t(kListRow) * 4;
    uint8_t* lists = static_cast<uint8_t*>(lists_(qi)) + (ro_ + r0) * lrow;
    if (sparse > 0 && !injected_) {
      if (split_) ctrl_ = tp_->rctl;   // pos = row r0's, n_active = n
      // q4_qsa_score(ctrl, idx_q, idx_keys, scores, stride) _PF - grid (ceil(nb / 256), ceil(n / 4)), nb the last row's
      // complete blocks; work-groups past their rows' blocks exit on their first instruction
      float* const q_r0 = reinterpret_cast<float*>(idx_q_()) + size_t(r0) * d_.idx_heads * d_.idx_dim;
      launch(kv_kernel(qv, "q4_qsa_score", 5), ((pos_ + r0 + n) / kq::kBlock + kq::kScoreWg - 1) / kq::kScoreWg,
             kq::pf_score_groups(n), 1,
             {PtrArg(ctrl()), PtrArg(q_r0), PtrArg(b().idx_keys_layer(l)), PtrArg(s_.scores.ptr()), arg_val(stride)});
      void* const diag = at(s_.diag, pf_diag_at(qi, R_) + size_t(ro_ + r0) * 8);
      if (pf_select_deep(pos_, C_)) {
        // q4_qsa_cand(ctrl, scores, stride, cand) - grid (kSelG, n), then q4_qsa_select_cand(ctrl, scores, stride,
        // cand, list, diag) - grid (1, n): the candidates after the chunk's score rows
        void* const cand = static_cast<uint8_t*>(s_.scores.ptr()) + size_t(C_) * stride * 4;
        launch(kc_(qv, "q4_qsa_cand"), kq::kSelG, n, 1,
               {PtrArg(ctrl()), PtrArg(s_.scores.ptr()), arg_val(stride), PtrArg(cand)});
        launch(kc_(qv, "q4_qsa_select_cand"), 1, n, 1,
               {PtrArg(ctrl()), PtrArg(s_.scores.ptr()), arg_val(stride), PtrArg(cand), PtrArg(lists), PtrArg(diag)});
      } else {
        // q4_qsa_select(ctrl, scores, stride, list, diag) - grid (1, n): decode's rule per row
        launch(kc_(qv, "q4_qsa_select"), 1, n, 1,
               {PtrArg(ctrl()), PtrArg(s_.scores.ptr()), arg_val(stride), PtrArg(lists), PtrArg(diag)});
      }
      ctrl_ = ctl_;
    }
    prefill::profile_wait(cx_, Phase::kAttnPrep);
    if (!split_) return;
    // this card's selection rows into the same rows of the peer's
    uint8_t* dst = tp_->host ? static_cast<uint8_t*>(tp_->stage_lists) + r0 * lrow
                             : static_cast<uint8_t*>(tp_->peer_lists) + (tp_->lists ? 0 : pf_list_at(qi, R_)) + r0 * lrow;
    const size_t bytes = size_t(n) * lrow;
    const uint32_t r = tp_->rank;
    if (tp_->bcs) {
      ze_event_handle_t ready = lists_ev(6 + r);
      cx_.signal(ready);
      ZE_CHECK(zeCommandListAppendMemoryCopy(tp_->bcs, dst, lists, bytes, lists_ev(4 + r), 1, &ready));
    } else {
      cx_.copy(dst, lists, bytes);
      cx_.signal(lists_ev(4 + r));
    }
  }
  // A QSA layer after its selection: the dense rows' flash, the sparse rows' attention over their lists, the gate,
  // o_proj (and tp's crossing).
  void attend(uint32_t l) {
    attend_rows(l);
    attend_out(l);
  }
  // the dense rows' flash and the sparse rows' attention of the chunk's (a run's) rows into o
  void attend_rows(uint32_t l) {
    const uint32_t sparse = C_ - dense_;
    void* lists = static_cast<uint8_t*>(lists_(d_.qsa_before(l))) + size_t(ro_) * kListRow * 4;
    void* q16 = run_rows(s_.q16, size_t(c_.q_heads) * d_.head_dim * 2);
    void* o = run_rows(s_.o, size_t(d_.head_dim) * 4);   // fp32 [heads][R][256]: the run's rows of every head
    void* kv_k = b().k_layer(l);
    void* kv_v = b().v_layer(l);
    // d_.kv8: the int8 rows and their scales - kv8.cl's flash for the dense rows (pf_flash_attn's
    // tiling, the scales in the score and in P), q4_pf_sparse_attn's KV8_I8S builds (int8 scores), kv8.cl's gate
    // (un-rotation first)
    void* ks = d_.kv8 ? b().k_scale_layer(l) : nullptr;
    void* vs = d_.kv8 ? b().v_scale_layer(l) : nullptr;
    if (dense_ > 0) {
      // pf_flash_attn(Q, Kc, Vc, O, pos, C, rows) _Q24KV2 - grid (ceil(dense / 8), 2 kv heads, GQA 12 / HPW 6): the
      // dense rows [0, dense) - causal over depth pos + dense; int8: pf_flash_attn_kv8(Q, Kc, Ks, Vc, Vs, O, pos, C, rows)
      const std::string fv =
          tp_ ? kq::tp_pf_flash_variant(sh()) : kq::pf_flash_q4_variant(sh());
      const uint32_t gx = (dense_ + kq::kPfFlashRpw - 1) / kq::kPfFlashRpw,
                     gz = c_.q_heads / c_.kv_heads / kq::pf_flash_hpw(c_.q_heads / c_.kv_heads);
      if (d_.kv8)
        launch(kv_kernel(kq::kv8_variant(fv), "pf_flash_attn_kv8", 9), gx, c_.kv_heads, gz,
               {PtrArg(q16), PtrArg(kv_k), PtrArg(ks), PtrArg(kv_v), PtrArg(vs), PtrArg(o),
                arg_val(pos_), arg_val(dense_), arg_val(R_)});
      else
        launch(kv_kernel(fv, "pf_flash_attn", 7), gx, c_.kv_heads, gz,
               {PtrArg(q16), PtrArg(kv_k), PtrArg(kv_v), PtrArg(o), arg_val(pos_), arg_val(dense_),
                arg_val(R_)});
    }
    if (sparse > 0) {
      // q4_pf_sparse_attn(Q, Kc, Vc, lists, O, r0, rows[, Ks, Vs]) - grid (sparse rows, 2 kv heads), after the flash
      // (whose last 8-row group may write rows past `dense`)
      const std::string sv = tp_ ? kq::tp_pf_sparse_attn_variant(sh()) : kq::pf_sparse_attn_variant(sh());
      if (i8s())
        launch(kv_kernel(kq::kv8_variant(sv) + "_I8S", "q4_pf_sparse_attn", 10), sparse, c_.kv_heads, 1,
               {PtrArg(q16), PtrArg(kv_k), PtrArg(kv_v), PtrArg(lists), PtrArg(o), arg_val(dense_),
                arg_val(R_), PtrArg(ks), PtrArg(vs), PtrArg(s_.ab.ptr())});
      else if (d_.kv8)   // the bf16 q (`l0`, or a chunk with dense rows): int8 scores on q quantised in the kernel
        launch(kv_kernel(kq::kv8_variant(sv) + "_I8SQ", "q4_pf_sparse_attn", 9), sparse, c_.kv_heads, 1,
               {PtrArg(q16), PtrArg(kv_k), PtrArg(kv_v), PtrArg(lists), PtrArg(o), arg_val(dense_),
                arg_val(R_), PtrArg(ks), PtrArg(vs)});
      else
        launch(kv_kernel(sv, "q4_pf_sparse_attn", 7), sparse, c_.kv_heads, 1,
               {PtrArg(q16), PtrArg(kv_k), PtrArg(kv_v), PtrArg(lists), PtrArg(o), arg_val(dense_),
                arg_val(R_)});
    }
    prefill::profile_wait(cx_, Phase::kAttnFlash);
  }
  // the gate over every row of the chunk (the pass), then o_proj (and tp's crossing)
  void attend_out(uint32_t l) {
    const loader::Q4Layer& L = part_.layer(l);
    // pf_attn_gate(o, qkv_partials, out, stride_h) _Q24KV2 - grid (24, C): out = rne(rne(o) x sigmoid(gate)); int8:
    // pf_attn_gate_kv8, the same arguments, o un-rotated first
    const std::string gv = tp_ ? kq::tp_pf_gate_variant(sh()) : kq::pf_gate_q4_variant(sh());
    launch(d_.kv8 ? kc_(kq::kv8_variant(gv), "pf_attn_gate_kv8") : kc_(gv, "pf_attn_gate"), c_.q_heads, C_, 1,
           {PtrArg(s_.o.ptr()), PtrArg(s_.partials.ptr()), PtrArg(s_.attn_out.ptr()), arg_val(uint32_t(R_ * d_.head_dim))});
    mixer_out(*L.qsa_o);
  }

  void moe(uint32_t l, const loader::Q4Layer& L) {
    require(L.router->shape.N == d_.router_n() && L.router->shape.K == d_.hidden && L.router->kind == model::WeightKind::Bf16,
            "the router is not bf16 [528][2560]");
    void* rt = at(s_.routes, pf_route_at(l, R_));
    // the router by the dense GEMM, rows at pitch kPfRouterPitch (768); q4_route's _P768 build
    // (decode's arithmetic, ROUTE_LN = 768) reads row m
    tiled_gemm(*L.router, s_.logits.as<float>());
    launch(kc_(kq::pf_route_gemm_variant(sh()), "q4_route"), 1, C_, 1, {PtrArg(s_.logits.ptr()), PtrArg(rt)});
    prefill::profile_wait(cx_, Phase::kMoeRoute);
    const uint32_t tmax = pf_tiles(d_, C_);
    const std::string v = kq::pf_moe_variant(sh());
    {
      // pf_moe_sort_mw (bitwise q4_pf_sort's buffers) + its work items
      const std::string sv = kernels::pf_moe_sort_mw_variant(d_.experts, d_.top_k);
      const uint32_t nblk = (C_ + 63) / 64, ib = pf_items(d_, C_);
      launch(kc_(sv, "pf_moe_hist"), nblk, 1, 1, {PtrArg(rt), PtrArg(s_.cnt.ptr()), arg_val(C_)});
      launch(kc_(sv, "pf_moe_scan"), 1, 1, 1,
             {PtrArg(s_.cnt.ptr()), PtrArg(s_.hdr.ptr()), PtrArg(s_.tiles.ptr()), PtrArg(s_.row_tok.ptr()),
              PtrArg(s_.items.ptr()), arg_val(C_), arg_val(tmax), arg_val(ib)});
      launch(kc_(sv, "pf_moe_scatter"), nblk, 1, 1,
             {PtrArg(rt), PtrArg(s_.cnt.ptr()), PtrArg(s_.row_tok.ptr()), PtrArg(s_.pair_row.ptr()), arg_val(C_)});
    }
    prefill::profile_wait(cx_, Phase::kMoeSort);
    // the _AIX gate||up (pf_moe_aix: q4m's and Flash-Next's widths, from kQ4AixMinRows rows; one card's walk and pp):
    // every row read from x through row_tok, no gather. The int8 pass runs the same bf16 expert GEMMs (but w4a8()): its
    // W4A8 gate||up (pf_moe_w4a8.cl) lost to them at every width and chunk (qwen4exp_pf_glue_test --q4m-w4a8, card 0, its
    // quantiser, int8 gather and the shared expert's _SHX included: Qwen4-35B-A3B one card 4096 rows 2738 -> 1689 us,
    // 512 rows 790 -> 669; a tp card 4096 rows 1581 -> 1242; Flash-Next one card 4096 rows 5202 -> 4595, tp 2921 ->
    // 2724)
    const bool aix = !tp_ && pf_moe_aix(d_, C_), w8 = w4a8();
    // w4a8(): the chunk's x to int8 a token and 64-k group (pf_quant_g64: xq and its scales in the partials, idle in the
    // MoE block), gathered with the scales into xg (pf_moe_gather_i8g), then pf_moe_w4a8 for the routed experts (a null
    // W_sh) beside the _SHX GEMM for the shared one (a null W)
    const std::string wv = kernels::pf_moe_w4a8_variant(d_.hidden, 2 * c_.moe_inter) + (L.expert_row ? "_TBL" : "");
    uint8_t* xq = static_cast<uint8_t*>(s_.partials.ptr());
    float* xs_tok = reinterpret_cast<float*>(xq + size_t(R_) * d_.hidden);
    float* xs_row = reinterpret_cast<float*>(static_cast<uint8_t*>(s_.xg.ptr()) + size_t(tmax) * kPfTm * d_.hidden);
    if (w8) {
      require(s_.partials.size() >= size_t(R_) * (d_.hidden + d_.hidden / 64 * 4) &&
                  s_.xg.size() >= size_t(tmax) * kPfTm * (d_.hidden + d_.hidden / 64 * 4),
              "the int8 rows of the W4A8 gate||up do not fit the partials and xg");
      launch(kc_(wv, "pf_quant_g64"), C_, 1, 1, {PtrArg(x_()), PtrArg(xq), PtrArg(xs_tok), arg_val(C_)});
      launch(kc_(wv, "pf_moe_gather_i8g"), tmax * kPfTm, 1, 1,
             {PtrArg(xq), PtrArg(xs_tok), PtrArg(s_.hdr.ptr()), PtrArg(s_.row_tok.ptr()), PtrArg(s_.xg.ptr()),
              PtrArg(xs_row)});
    } else if (!aix) {
      // q4_pf_gather_routed(x, hdr, row_tok, xg) - grid (tmax x TM); the int4 shared expert's gate||up reads its
      // rows from x itself (the _SHX binaries), so the gather writes the routed rows only
      launch(kc_(v, "q4_pf_gather_routed"), tmax * kPfTm, 1, 1,
             {PtrArg(x_()), PtrArg(s_.hdr.ptr()), PtrArg(s_.row_tok.ptr()), PtrArg(s_.xg.ptr())});
    }
    prefill::profile_wait(cx_, Phase::kMoeGather);
    {
      // pf_moe_q4gemm over the work items, the int4 blocks read in place (bitwise the batch
      // walk)
      const uint32_t ib = pf_items(d_, C_);
      const uint32_t NG = 2 * c_.moe_inter;
      // The expert tier: with a table row the _TBL GEMMs read each block from its address - the
      // misses straight from pinned host memory, each block once a chunk at the bus rate (2026-11-15, 4 real-width
      // layers all on host: 4096 rows in 978 ms; copying each layer's misses to VRAM first, in order, took 1052 ms - a
      // copy-engine ring overlapped with the previous layer's work is the lever, not built)
      const bool tbl = L.expert_row != nullptr;
      const void* row = L.expert_row;
      if (staged(l)) {   // the read ahead: wait for the layer's copy, read through its staged row
        ring_feed(true);
        cx_.wait_event(ring_->ev->handle(2 * (l - part_.first)));
        row = ring_->rows + size_t(l - part_.first) * 2 * d_.experts * 8;
      }
      const void* w_gu = tbl ? row : L.gate_up->ptr();
      const void* w_dn = tbl ? static_cast<const uint8_t*>(row) + size_t(d_.experts) * 8 : L.down->ptr();
      // tp: the card's half of every expert - gate||up 2560 x 640 (128 columns a work-group), the
      // down over its K half into bf16 rows (yf), then the card's partial of the block's output
      l0::Kernel& gu = kc_(tp_ ? kq::tp_pf_moe_gu_variant(tbl, sh()) : kq::pf_moe_gu_variant(tbl, sh()), "pf_moe_q4gemm");
      l0::Kernel& dn = kc_(tp_ ? kq::tp_pf_moe_dn_variant(tbl, sh())
                               : kernels::pf_moe_q4gemm_variant(d_.moe_inter, d_.hidden, false, tbl),
                           "pf_moe_q4gemm");
      const uint32_t gu_wg = tp_ ? kq::kTpPfGuWgN : kernels::pf_moe::kQ4WgN;
      l0::Kernel* gx = aix ? &kc_(kq::pf_moe_gu_aix_variant(tbl, sh()), "pf_moe_q4gemm") : nullptr;
      if (tbl) {   // the host-memory experts are reached through the table row
        gu.indirect_host();
        dn.indirect_host();
        if (gx) gx->indirect_host();
      }
      const uint16_t* sig = kc_.silu_table(cx_);   // the gate||up's SiLU table (SILU_SIG)
      if (w8) {
        launch(gu, NG / gu_wg, ib, 1,
               {PtrArg(s_.items.ptr()), PtrArg(s_.xg.ptr()), PtrArg(nullptr),
                PtrArg(L.shared->ptr()), PtrArg(s_.h.ptr()), PtrArg(x_()), PtrArg(s_.hdr.ptr()), PtrArg(sig)});
        l0::Kernel& wk = kc_(wv, "pf_moe_w4a8");
        if (tbl) wk.indirect_host();
        launch(wk, NG / gu_wg, ib, 1,
               {PtrArg(s_.items.ptr()), PtrArg(s_.xg.ptr()), PtrArg(xs_row), PtrArg(w_gu), PtrArg(nullptr),
                PtrArg(s_.h.ptr())});
      } else if (aix) {
        launch(*gx, NG / kq::pf_moe_gu_aix_cols(sh()), ib, 1,
               {PtrArg(s_.items.ptr()), PtrArg(x_()), PtrArg(w_gu), PtrArg(L.shared->ptr()), PtrArg(s_.h.ptr()),
                PtrArg(s_.row_tok.ptr()), PtrArg(sig)});
      } else {
        launch(gu, NG / gu_wg, ib, 1,
               {PtrArg(s_.items.ptr()), PtrArg(s_.xg.ptr()), PtrArg(w_gu),
                PtrArg(L.shared->ptr()), PtrArg(s_.h.ptr()), PtrArg(x_()), PtrArg(s_.hdr.ptr()), PtrArg(sig)});
      }
      prefill::profile_wait(cx_, Phase::kMoeGemm);
      launch(dn, d_.hidden / kernels::pf_moe::kQ4WgN, ib, 1,
             {PtrArg(s_.items.ptr()), PtrArg(s_.h.ptr()), PtrArg(w_dn), PtrArg(at(*L.shared, L.shared_down_offset)),
              PtrArg(tp_ ? static_cast<void*>(tp_->yf) : s_.xg.ptr())});
      prefill::profile_wait(cx_, Phase::kMoeGemm);
      if (ring_ && ring_->issue_rest) {   // the layer's buffer is free: the layer two on copies into it
        ze_event_handle_t released = ring_->ev->handle(2 * (l - part_.first) + 1);
        cx_.signal(released);
        if (l + 2 < part_.end) ring_copy(l + 2, released);
      }
    }
    if (tp_) {
      // q4_pf_moe_combine_tp(route, hdr, pair_row, yf, out, C) - grid (2560 / 512, C): the card's bf16 partial into its
      // fold slice, then the crossing
      launch(kc_(kq::tp_pf_combine_variant(sh()), "q4_pf_moe_combine_tp"), d_.hidden / kq::kPfCombineCols, C_, 1,
             {PtrArg(rt), PtrArg(s_.hdr.ptr()), PtrArg(s_.pair_row.ptr()), PtrArg(tp_->yf), PtrArg(row_out(true)),
              arg_val(C_)});
      prefill::profile_wait(cx_, Phase::kMoeCombine);
      src_ = HcSrc::Halves;
      cross(true);
      return;
    }
    if (!keep_moe_output_ && pf_fold_moe(d_, l, part_.end)) {
      // The next layer's first HC reads the sorted rows while they are still in this walk's scratch.
      moe_route_ = rt;
      src_ = HcSrc::Y;
      y_slices_ = false;
      return;
    }
    // q4_pf_moe_combine(route, hdr, pair_row, y, out, C) - grid (2560 / 512, C): the block's y (NOT folded into H)
    launch(kc_(v, "q4_pf_moe_combine"), d_.hidden / kq::kPfCombineCols, C_, 1,
           {PtrArg(rt), PtrArg(s_.hdr.ptr()), PtrArg(s_.pair_row.ptr()), PtrArg(s_.xg.ptr()), PtrArg(y_()), arg_val(C_)});
    prefill::profile_wait(cx_, Phase::kMoeCombine);
    src_ = HcSrc::Y;
    y_slices_ = false;
  }

  // A mixer's row-parallel linear (out_proj / o_proj) into the unit's output. tp: past kPfSmallMaxRows rows the card's
  // partial rounded once to bf16, as the MoE's (half the bytes to write, cross and fold; the small-M GEMM writes fp32
  // only), then the crossing.
  // One card's MoE model past kPfSmallMaxRows: the partial written as bf16 too (pf_gemm_T0_B16 / pf_gemm_i8_B16, rne of
  // each fp32 sum) and folded as _Y - bitwise the _S1 fold's rne(0 + sum) (a GEMM's sum is never -0) at half the bytes
  // the GEMM writes and the fold reads (Qwen4-35B-A3B, 4096 rows: 2 x 16.8 MB a mixer).
  void mixer_out(const loader::DeviceWeight& w) {
    const bool halves = tp_ && rows_ > prefill::kPfSmallMaxRows;
    const bool bf16 = !tp_ && !d_.dense() && rows_ > prefill::kPfSmallMaxRows;
    slices_ = row_out(halves);
    linear(w, s_.attn_out.ptr(), slices_, pf_ld(d_.hidden), halves || bf16);
    src_ = halves ? HcSrc::Halves : bf16 ? HcSrc::Y : HcSrc::Slices;
    y_slices_ = bf16;
    if (tp_) cross(halves);
  }

  // --- the crossing (qwen4exp_prefill.h, Q4TpPrefill) --------------------------------------------
  // a dense model: down's fp32 slices (tp: the two cards'); tp's MoE: the cards' bf16 halves
  HcSrc moe_src() const { return d_.dense() ? HcSrc::Slices : tp_ ? HcSrc::Halves : HcSrc::Y; }
  // Where a row-parallel unit's output goes: the partials (one card), or this card's slice of the unit's fold slot.
  // `halves`: tp's MoE, whose slices are bf16 (the slot's first half).
  void* row_out(bool halves = false) const {
    if (!tp_) return s_.partials.ptr();
    const size_t off = size_t(tp_->rank) * R_ * d_.hidden;
    return halves ? static_cast<void*>(reinterpret_cast<uint16_t*>(tp_->fold[unit_ & 1u]) + off)
                  : static_cast<void*>(tp_->fold[unit_ & 1u] + off);
  }
  // This card's slice into the peer's slot and sent(rank, u); tp_wait appends the wait for the peer's, after the
  // peer's unit u has been appended (prefill_pair_tp), and points the next combine at the slot.
  // with the card's copy-engine list the compute list signals ready(rank, u) and the copy runs there
  // after it, beside the next unit's compute (the pair's other chunk), signalling sent(rank, u).
  void cross(bool halves = false) {
    const uint32_t u = unit_++, r = tp_->rank;
    require(u < tp_->units, "more row-parallel units than 2 x layers");
    // the row split: only the peer's rows of this card's slice (the peer folds those, this card its own)
    const uint32_t p0 = !rsplit_ ? 0 : r == 1 ? 0 : tp_rows_cut(C_), pn = rsplit_ ? C_ - mine_ : C_;
    const size_t e = halves ? 2 : 4, off = (size_t(r) * R_ + p0) * d_.hidden * e;   // bytes: the slices' element size
    halves_[u] = halves;
    void* dst = reinterpret_cast<uint8_t*>(tp_->host ? tp_->stage_fold[u & 1u] : tp_->peer_fold[u & 1u]) + off;
    const void* src = reinterpret_cast<const uint8_t*>(tp_->fold[u & 1u]) + off;
    const size_t bytes = size_t(pn) * d_.hidden * e;
    if (tp_->bcs) {
      ze_event_handle_t ready = tp_->ev->handle(tp_->ev_off + (2 + r) * tp_->units + u);
      cx_.signal(ready);
      ZE_CHECK(zeCommandListAppendMemoryCopy(tp_->bcs, dst, src, bytes, sent(r, u), 1, &ready));
      ring_feed();
    } else {
      cx_.copy(dst, src, bytes);
      cx_.signal(sent(r, u));
    }
  }
  ze_event_handle_t sent(uint32_t card, uint32_t u) const { return tp_->ev->handle(tp_->ev_off + card * tp_->units + u); }
  // --- the host-memory experts read ahead (qwen4exp_prefill.h, Q4PfRing) -------------------------------------------------
  bool staged(uint32_t l) const { return ring_ && !ring_->segs[l - part_.first].empty(); }
  // Layer l's copies into its buffer on the ring's copy-engine list after `wait` (null: none), the last signalling
  // staged(l).
  void ring_copy(uint32_t l, ze_event_handle_t wait) {
    if (!staged(l)) return;
    const uint32_t i = l - part_.first;
    const std::vector<Q4PfRingSeg>& segs = ring_->segs[i];
    if (ring_->defer && wait) {   // tp: in pieces, each after a crossing (ring_feed)
      std::deque<Q4PfRingPiece>& q = *ring_->defer;
      const size_t at = q.size();
      for (const Q4PfRingSeg& g : segs)
        for (size_t o = 0; o < g.bytes; o += kRingPiece)
          q.push_back({static_cast<uint8_t*>(ring_->stage[i & 1u]) + g.off + o, static_cast<const uint8_t*>(g.src) + o,
                       std::min(kRingPiece, g.bytes - o), nullptr, nullptr});
      q[at].wait = wait;
      q.back().done = ring_->ev->handle(2 * i);
      return;
    }
    for (size_t k = 0; k < segs.size(); ++k) {
      const bool first = k == 0, last = k + 1 == segs.size();
      ZE_CHECK(zeCommandListAppendMemoryCopy(ring_->list, static_cast<uint8_t*>(ring_->stage[i & 1u]) + segs[k].off,
                                             segs[k].src, segs[k].bytes, last ? ring_->ev->handle(2 * i) : nullptr,
                                             first && wait ? 1 : 0, first && wait ? &wait : nullptr));
    }
  }
  // The deferred pieces onto the crossing list after a crossing: up to kRingPiece bytes, or (`all`) every one - before
  // a staged layer's wait, so its copy is on a list.
  static constexpr size_t kRingPiece = size_t{24} << 20;
  void ring_feed(bool all = false) {
    if (!ring_ || !ring_->defer) return;
    std::deque<Q4PfRingPiece>& q = *ring_->defer;
    for (size_t sent = 0; !q.empty() && (all || sent < kRingPiece); q.pop_front()) {
      Q4PfRingPiece& p = q.front();
      ZE_CHECK(zeCommandListAppendMemoryCopy(tp_->bcs, p.dst, p.src, p.bytes, p.done, p.wait ? 1 : 0,
                                             p.wait ? &p.wait : nullptr));
      sent += p.bytes;
    }
  }
  void ring_begin() {
    if (!ring_ || !ring_->issue_first) return;
    for (uint32_t l = part_.first; l < std::min(part_.end, part_.first + 2); ++l) ring_copy(l, nullptr);
  }
  // The chunk's residual rows and inject weights (tp: the pair's second chunk has its own, Q4TpPrefill::H / inj; pp:
  // the pair's first, Q4PfOwnRows) and its MoE output (pp's pair: the first chunk's own).
  // (a pass: from the current run's first row)
  void* H_() const {
    return static_cast<uint8_t*>(tp_ && tp_->H ? tp_->H : own_ ? own_->H : s_.H.ptr()) + size_t(ro_) * d_.hc_n() * 2;
  }
  void* inj_() const {
    return static_cast<uint8_t*>(tp_ && tp_->inj ? tp_->inj : own_ ? own_->inj : s_.inj.ptr()) + size_t(ro_) * d_.hc * 4;
  }
  // The chunk's x (tp: its own, Q4TpPrefill::x); and this card's rows of x, H and inj (from r0_: the split's)
  void* x_() const { return tp_ && tp_->x ? tp_->x : s_.x.ptr(); }
  uint8_t* xo_() const { return static_cast<uint8_t*>(x_()) + size_t(r0_) * d_.hidden * 2; }
  uint8_t* Ho_() const { return static_cast<uint8_t*>(H_()) + size_t(r0_) * d_.hc_n() * 2; }
  uint8_t* injo_() const { return static_cast<uint8_t*>(inj_()) + size_t(r0_) * d_.hc * 4; }
  void* y_() const { return own_ ? own_->y : s_.y.ptr(); }
  // The peer's rows under the row split (tp_rows_cut: card 0 [0, cut), card 1 the rest).
  uint32_t peer_r0() const { return tp_->rank == 0 ? tp_rows_cut(C_) : 0; }
  uint32_t peer_rows() const { return tp_->rank == 0 ? C_ - tp_rows_cut(C_) : tp_rows_cut(C_); }
  // The receiving end of a crossing: wait for the peer's `sent`; on the host route, then copy the peer's stage into
  // `dst`. The copy goes on the compute list, which only waits here anyway. The card has one copy engine, so on the
  // copy-engine list a pull queues behind the card's own send and the read ahead's pieces (Flash-Next, a cold 26k-id
  // prompt: 8.66 s with the pulls there, 7.15 s here). Called at the wait site, after the peer's signal is appended.
  void pull(void* dst, const void* peer_stage, size_t bytes, ze_event_handle_t sent) {
    cx_.wait_event(sent);
    if (tp_->host) cx_.copy(dst, peer_stage, bytes);
  }
  // QSA layer qi's selection rows: the injected ones, the pair's second chunk's one layer (tp), or the scratch's.
  void* lists_(uint32_t qi) const {
    if (injected_) return at(*injected_, pf_list_at(qi, R_));
    return tp_ && tp_->lists ? tp_->lists : at(s_.lists, pf_list_at(qi, R_));
  }
  // Row `row` of the chunk's event block at this unit (Q4TpPrefill::rctl: 4 + card sent, 6 + card ready).
  ze_event_handle_t lists_ev(uint32_t row) const { return tp_->ev->handle(tp_->ev_off + row * tp_->units + unit_); }

  // --- the MTP head's pass -------------------------------------------------------------------------------
  // A bf16 linear's columns [n_from, n_to) over `rows` rows of x (pitch K): per slab kol_pf_bf16_slab then pf_gemm_T0
  // into out + n0 at pitch ld.
  void bf16_cols(const void* w, uint32_t K, uint32_t N, uint32_t n_from, uint32_t n_to, uint32_t rows, const void* x,
                 void* out, uint32_t ld) {
    require(K % 64 == 0 && N % 16 == 0 && n_from % kPfSlab == 0, "a head linear is not whole k-groups / slabs");
    require(s_.slab.size() >= size_t(K) * kPfSlab * 2, "the slab buffer is smaller than [K][1024]");
    l0::Kernel& sk = kc_(kq::pf_bf16_slab_variant(K, N), "kol_pf_bf16_slab");
    for (uint32_t n0 = n_from; n0 < n_to;) {
      const uint32_t ns = pf_slab_width(N, n0);
      launch(sk, ns / 16, K / 8, 1, {PtrArg(w), PtrArg(s_.slab.ptr()), arg_val(n0), arg_val(ns)});
      prefill::profile_wait(cx_, Phase::kSlabDequant);
      const prefill::GemmBatch gb{rows, K, ns, 1, K, ns, ld, 0, 0, 0};
      prefill::gemm_l0(cx_, kc_, gb, static_cast<const uint16_t*>(x), s_.slab.as<uint16_t>(),
                       static_cast<float*>(out) + n0, false, wide_);
      ++n_;
      prefill::profile_wait(cx_, Phase::kSlabGemm);
      n0 += ns;
    }
  }

  // The head's pass (qwen4exp_prefill.h, Qwen4ExpMtpPrefill): the chunk's R rows, then the head over its rows.
  void mtp_pass() {
    combine(moe_src(), false, nullptr);   // _Y_NN (tp: _B2_NN; a dense model: _S1_NN, under tp _S2_NN): the chunk's
                                          // pre-mixer H (R_{pos} .. R_{pos+C-1})
    run_each([&] { mtp_rows(); }, d_.layers);
  }
  // the head's pass over the chunk's (a run's) materialised rows, its R row C last into its hh row 0
  void mtp_rows() {
    Qwen4ExpMtpBuffers& mb = *mtp_->bufs;
    const size_t row = size_t(d_.hc_n()) * 2;
    cx_.copy(at(*mtp_->R, 0), mb.hh_row(0), row);                       // R_{pos-1}
    cx_.copy(at(*mtp_->R, row), H_(), size_t(C_) * row);          // rows 1..C
    const uint32_t rows = mtp_prefill_rows(pos_, C_), r0 = C_ - rows;   // pos 0: no R_{-1}, the head starts at row 1
    if (rows > 0) {
      ctrl_ = mtp_->hctl;
      const loader::Q4MtpFcOffsets fo = loader::q4_mtp_fc_offsets(d_);
      const l0::Mem& fc = *part_.mtp_fc;
      const loader::Q4Layer& L = *part_.mtp;
      void* xh = s_.xg.ptr();                                   // bf16 [rows][10240] = [4 rows][2560]
      void* xe = at(s_.xg, size_t(R_) * d_.hc_n() * 2);         // bf16 [rows][2560]
      const std::string v = kq::mtp_variant(R_, true, sh());
      // q4_mtp_norm(ctrl, R, embed, w_e, w_h, xe, xh, ids) _PF - grid (1 + 4, rows): R_{q} and t_{q+1} for the head's
      // rows q = pos - 1 + r0 .. (the chunk's ids from r0)
      launch(kc_(v, "q4_mtp_norm"), 1 + d_.hc, rows, 1,
             {PtrArg(ctrl()), PtrArg(at(*mtp_->R, size_t(r0) * row)), PtrArg(mtp_->embed), PtrArg(at(fc, fo.norm_embedding)),
              PtrArg(at(fc, fo.norm_hidden)), PtrArg(xe), PtrArg(xh), PtrArg(ids_ + r0)});
      prefill::profile_wait(cx_, Phase::kNorm);
      bf16_cols(at(fc, fo.fc_embedding), d_.hidden, d_.hidden, 0, d_.hidden, rows, xe, s_.o.ptr(), d_.hidden);
      void* part = mtp_->partials ? mtp_->partials->ptr() : s_.partials.ptr();   // tp: the head's own rows
      void* q16 = mtp_->q16 ? mtp_->q16->ptr() : s_.q16.ptr();
      bf16_cols(at(fc, fo.fc_hidden), d_.hidden, d_.hidden, 0, d_.hidden, rows * d_.hc, xh, part, d_.hidden);
      // q4_mtp_fuse(ctrl, fe, fh, H) - grid (10240 / 256, rows): the head layer's input, materialised
      launch(kc_(v, "q4_mtp_fuse"), d_.hc_n() / kq::kMtpWg, rows, 1,
             {PtrArg(ctrl()), PtrArg(s_.o.ptr()), PtrArg(part), PtrArg(H_())});
      prefill::profile_wait(cx_, Phase::kNorm);
      src_ = HcSrc::None;
      rows_ = rows;
      hc(*L.hc_attn, false);   // combine _X, the down||inject slab + pf_gemm, up_mix _D512 -> x (the head's rows)
      rows_ = C_;
      // the k||v columns of q||gate||k||v only (the K / V the head attends later), the indexer
      require(d_.q_n() * 2 % kPfSlab == 0, "q||gate is not whole slabs");
      bf16_cols(L.qsa_qkvg->mem.ptr(), d_.hidden, d_.qkvg_n(), 2 * d_.q_n(), d_.qkvg_n(), rows, x_(), part,
                pf_ld(d_.qkvg_n()));
      bf16_cols(L.qsa_idx->mem.ptr(), d_.hidden, d_.idx_n(), 0, d_.idx_n(), rows, x_(), s_.idx_f32.ptr(),
                pf_ld(d_.idx_n()));
      // pf_attn_prep(ctrl, qkv_partials, fa_small, rope, attn_q, attn_gate, kv_k, kv_v) q16 _KVO - grid (2, rows): the
      // head's K / V at its positions; the kv heads only (the q heads' rows went to q16, which nothing reads)
      if (d_.kv8)   // kv8.cl's writer, the kv heads only (_KVO), and the scales
        launch(kv_kernel(kq::kv8_variant(kernels::kv_only(kq::pf_attn_prep_q4_variant(sh()))), "attn_prep_kv8", 10),
               d_.kv_heads, rows, 1,
               {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()), PtrArg(q16),
                PtrArg(nullptr), PtrArg(mb.k()), PtrArg(mb.v()), PtrArg(mb.k_scale()), PtrArg(mb.v_scale())});
      else
        launch(kv_kernel(kernels::kv_only(kq::pf_attn_prep_q4_variant(sh())), "pf_attn_prep", 8), d_.kv_heads, rows, 1,
               {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()), PtrArg(q16),
                PtrArg(nullptr), PtrArg(mb.k()), PtrArg(mb.v())});
      const std::string qv = kq::pf_qsa_variant(R_, false, sh());
      // q4_qsa_prep(ctrl, idx_f32, small, rope, idx_q, tail, idx_keys) _PF - grid (5, rows); q4_qsa_ring - grid (1, 8)
      launch(kv_kernel(qv, "q4_qsa_prep", 7), d_.idx_heads + 1, rows, 1,
             {PtrArg(ctrl()), PtrArg(s_.idx_f32.ptr()), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
              PtrArg(s_.idx_q.ptr()), PtrArg(mb.idx_tail.ptr()), PtrArg(mb.keys())});
      launch(kc_(qv, "q4_qsa_ring"), 1, kIdxTail, 1, {PtrArg(ctrl()), PtrArg(s_.idx_f32.ptr()), PtrArg(mb.idx_tail.ptr())});
      prefill::profile_wait(cx_, Phase::kAttnPrep);
      ctrl_ = ctl_;
    }
    cx_.copy(mb.hh_row(0), at(*mtp_->R, size_t(C_) * row), row);       // R_{pos+C-1}: the next chunk's row 0
  }

  prefill::Context& cx_;
  prefill::KernelCache& kc_;
  Qwen4ExpPrefillScratch& s_;
  const loader::Q4LoadedModel& m_;
  const loader::Q4DevicePart& part_;
  const model::Qwen4ExpDesc& d_;
  const model::Qwen4ExpDesc& c_;   // the card's descriptor under tp (q4_tp_card), else d_
  // the chunk's (a pass: the run's inside run_each, the first run's and the pass's rows outside)
  Qwen4ExpBuffers* bp_;
  Qwen4ExpBuffers& b() const { return *bp_; }
  uint32_t pos_, C_;
  const l0::Mem* injected_;
  const bool two_;
  uint32_t dense_;
  const Qwen4ExpMtpPrefill* mtp_;   // the head's pass (the last device), or null
  const Control* ctl_;              // this chunk's Control (its slot; qwen4exp_prefill.h); a pass's: n_active its rows
  const uint32_t* ids_;             // this chunk's ids (its slot of s.ids)
  const Q4TpPrefill* tp_;           // a tensor-parallel card's chunk, or null
  const Q4PfRing* ring_;            // the host-memory experts read ahead, or null (read in place)
  const Q4PfOwnRows* own_;          // the pp pair's first chunk's own rows, or null (the scratch's)
  const Q4PfTaps* taps_;            // the drafter's taps of this chunk, or null
  const void* ple_stage_;           // --n-gram-location ssd: the chunk's staged PLE q rows ([C][16][160], host), or null
  // a pass (prefill_pass): its runs, and inside run_each the current run's first row of the pass (0 outside: the
  // residual rows and inject weights from the pass's row 0)
  std::span<const Q4PfRun> runs_;
  std::function<void(uint32_t, uint32_t, bool)> before_;   // prefill_pass's `before`, or empty
  uint32_t ro_ = 0;
  std::vector<uint8_t> halves_;   // per unit: its crossing's element size was 2 (bf16 halves), else 4 (tp_wait's pull)
  const void* moe_route_ = nullptr;
  bool keep_moe_output_ = false;
  int pending_layer_ = -1;          // the layer whose output the next combine of a MoE's y materialises
  bool split_;                      // tp: the indexer split by rows on this chunk (tp_split_rows; a pass: never)
  bool attend_ = false;             // tp: the unit's QSA layer attends in tp_rest, after the peer's selection rows
  uint32_t unit_ = 0;               // tp: the row-parallel units crossed so far this chunk
  const float* fold_ = nullptr;     // tp: the fold slot the pending combine reads
  const void* ctrl_;                // ctl_, or the head's chunk Control for its pass
  uint32_t rows_;                   // the rows a combine / up_mix / linear covers: C, or the head's rows
  const uint32_t R_;                // the scratch's chunk rows (kPfC or kPfCWide): every [rows] stride, the M builds
  const bool wide_;                 // a chunk past kPfC rows - the block-store slabs, pf_gemm_T0_R
  // tp: the gated residuals split by rows (Q4TpChunk::rsplit) - this card's first row and rows of the chunk (0 and C
  // without the split); its fold, norm and up-mix cover those, the blocks every row
  const bool rsplit_;
  const uint32_t r0_, mine_;
  HcSrc src_ = HcSrc::None;
  void* slices_ = nullptr;   // what a pending Slices combine folds off the card (tp: fold_)
  bool y_slices_ = false;    // the pending _Y fold reads slices_ (a mixer's bf16 partial), not y_()
  size_t n_ = 0;
};

}  // namespace

Qwen4ExpPrefillScratch::Qwen4ExpPrefillScratch(l0::Context& ctx, const model::Qwen4ExpDesc& d, uint32_t max_len_,
                                               uint32_t rows_)
    : ids(ctx, l0::MemKind::Host, prefill_sizes(d, max_len_, rows_).ids),
      H(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).H),
      xn(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).xn),
      x(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).x),
      down_f32(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).down_f32),
      inj(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).inj),
      partials(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).partials),
      slab(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).slab),
      idx_f32(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).idx_f32),
      idx_q(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).idx_q),
      scores(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).scores),
      lists(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).lists),
      diag(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).diag),
      q16(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).q16),
      o(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).o),
      attn_out(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).attn_out),
      ab(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).ab),
      gdn(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).gdn),
      logits(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).logits),
      routes(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).routes),
      hdr(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).hdr),
      tiles(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).tiles),
      row_tok(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).row_tok),
      pair_row(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).pair_row),
      xg(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).xg),
      h(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).h),
      y(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).y),
      w(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).w),
      ple_ids(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).ple_ids),
      cnt(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).cnt),
      items(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).items),
      desc(d),
      max_len(max_len_),
      rows(rows_) {}

size_t Qwen4ExpPrefillScratch::bytes() const { return gs::buffer_bytes<l0::Mem, PrefillSizes>(*this); }

void prefill_chunk(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                   const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t pos, uint32_t C,
                   const l0::Mem* injected, bool two_cards, const Qwen4ExpMtpPrefill* mtp, const Control* ctl,
                   const uint32_t* ids, const Q4PfRing* ring, const Q4PfTaps* taps, const void* ple_stage,
                   uint32_t rows) {
  Walk(cx, kc, s, m, part, b, pos, C, injected, two_cards, mtp, ctl, ids, nullptr, ring, nullptr, taps, ple_stage, false,
       rows)
      .run();
}

namespace {
// a pass's runs: back to back, each its buffers, Control and ids, within max_len, every one with the head's pass or none
void check_runs(std::span<const Q4PfRun> runs) {
  uint32_t total = 0;
  for (const Q4PfRun& r : runs) {
    require(r.row0 == total && r.C > 0 && r.b && r.ctl && r.ids && (r.mtp != nullptr) == (runs[0].mtp != nullptr) &&
                size_t(r.pos) + r.C <= r.b->max_len && r.ids == runs[0].ids + r.row0,
            "a pass's runs are back to back, each its buffers, Control and ids, within max_len, every one with the "
            "head's pass or none");
    total += r.C;
  }
}
}  // namespace

void prefill_pass(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                  const loader::Q4DevicePart& part, const Control* ctl, std::span<const Q4PfRun> runs, const Q4PfRing* ring,
                  uint32_t rows, const std::function<void(uint32_t h, uint32_t l, bool ple)>& before) {
  require(!runs.empty() && part.first == 0 && part.end == m.desc.layers && !m.placement.tp,
          "a pass is one device's walk over every layer, of at least one run");
  check_runs(runs);
  uint32_t total = 0;
  for (const Q4PfRun& r : runs) total += r.C;
  Walk w(cx, kc, s, m, part, *runs[0].b, runs[0].pos, total, nullptr, false, runs[0].mtp, ctl, runs[0].ids, nullptr,
         ring, nullptr, nullptr, runs[0].ple_stage, false, rows);
  w.set_runs(runs, before);
  w.run();
}

void prepare_mixer_slabs(l0::Context& ctx, prefill::Context& cx, prefill::KernelCache& kc,
                         loader::Q4DevicePart& part, size_t bytes, prefill::Int8State* i8) {
  if (!bytes) return;
  auto storage = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes);
  size_t offset = 0;
  decltype(part.mixer_weights) weights;
  for (const loader::Q4Layer& layer : part.layers)
    for (const loader::DeviceWeight* w : {layer.gdn_qkvz.get(), layer.gdn_out.get(), layer.qsa_qkvg.get(), layer.qsa_o.get()}) {
      if (!w) continue;
      const uint32_t K = w->shape.K, N = w->shape.N;
      if (i8) {   // the int8 walk's requant of each slab (the scales prepare_pf_int8's), the slabs back to back
        const uint32_t Kq = int8_padded_k(K);
        l0::Kernel& rq = kc(kernels::pf_requant_rot_variant(0, K != Kq), "pf_requant_rot");
        const std::pair<l0::Mem, l0::Mem>& sc = i8->scales(cx, kc, *w);
        uint8_t* slab = at(*storage, offset);
        for (uint32_t n0 = 0; n0 < N;) {
          const uint32_t ns = pf_slab_width(N, n0);
          cx.launch(rq, ns / 16, Kq / 1024, 1,
                    {PtrArg(w->mem.ptr()), PtrArg(w->scales->ptr()), PtrArg(i8->sign_bits(Kq).ptr()),
                     PtrArg(sc.second.ptr()), PtrArg(slab + size_t(Kq) * n0), arg_val(n0), arg_val(N), arg_val(K),
                     arg_val(ns)});
          n0 += ns;
        }
        weights.emplace(w, slab);
        offset += size_t(Kq) * N;
        continue;
      }
      const bool tail = kq::pf_int4_slab_tail(N);
      l0::Kernel& sk = kc(kq::pf_int4_slab_variant(K, N, false), tail ? "pf_int4_slab_dequant" : "pf_dequant_slab");
      uint16_t* slab = reinterpret_cast<uint16_t*>(at(*storage, offset));
      for (uint32_t n0 = 0; n0 < N;) {
        const uint32_t ns = pf_slab_width(N, n0);
        const PtrArg out(slab + size_t(n0) * K);
        if (tail)
          cx.launch(sk, ns / 16, K / 64, 1, {PtrArg(w->mem.ptr()), PtrArg(w->scales->ptr()), out, arg_val(n0), arg_val(ns)});
        else
          cx.launch(sk, ns / 16, K / 64, 1, {PtrArg(w->mem.ptr()), PtrArg(w->scales->ptr()), out, arg_val(n0)});
        n0 += ns;
      }
      weights.emplace(w, slab);
      offset += size_t(K) * pf_ld(N) * sizeof(uint16_t);
    }
  cx.wait();
  require(offset == bytes, "the resident mixer slabs do not match the prefill plan");
  (void)cx.take_launch_metrics();
  part.mixer_weights = std::move(weights);
  part.mixer_slab = std::move(storage);
}

void prepare_hc_slabs(l0::Context& ctx, prefill::Context& cx, prefill::KernelCache& kc, const model::Qwen4ExpDesc& d,
                      loader::Q4DevicePart& part, size_t bytes) {
  if (!bytes) return;
  const kq::Q4Shapes& sh = kq::shapes(d);
  const loader::Q4HcOffsets o = loader::q4_hc_offsets(d, true);
  const uint32_t K = d.hc_n(), LD = kq::kPfHcDownLd, K2 = 2 * d.hc_low;
  const bool requant = d.pf_int8 && bytes == hc_slab_plan(d, part.first, part.end).bytes;
  auto storage = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes);
  l0::Kernel& down = kc(kq::pf_hc_slab_variant(sh), "q4_hc_slab_i8");
  l0::Kernel& up = kc(kq::pf_hc_up_gemm_variant(kPfC, sh), "q4_hc_up_slab_i8");
  l0::Kernel* up_i8 = requant ? &kc(kq::pf_hc_up_gemm_variant(kPfC, sh), "q4_hc_up_requant") : nullptr;
  size_t offset = 0;
  decltype(part.hc_slabs) slabs;
  for (const loader::Q4Layer& layer : part.layers)
    for (const l0::Mem* block : {layer.hc_attn.get(), layer.hc_mlp.get()}) {
      uint16_t* p = reinterpret_cast<uint16_t*>(at(*storage, offset));
      cx.launch(down, LD / 16, K / 8, 1, {PtrArg(at(*block, o.down)), PtrArg(p), arg_val(0u), arg_val(LD)});
      cx.launch(up, K / 16, K2 / 8, 1, {PtrArg(at(*block, o.up)), PtrArg(p + size_t(K) * LD), arg_val(0u), arg_val(K)});
      slabs.emplace(block, p);
      offset += (size_t(K) * LD + size_t(K2) * K) * 2;
      if (up_i8) {
        auto* w = static_cast<uint8_t*>(at(*storage, offset));
        cx.launch(*up_i8, K / 16, 1, 1,
                  {PtrArg(at(*block, o.up)), PtrArg(w), PtrArg(w + size_t(K2 / 2) * K)});
        offset += size_t(K) * (K2 / 2 + sizeof(float));
      }
    }
  cx.wait();
  require(offset == bytes, "the resident hyper-connection slabs do not match the prefill plan");
  (void)cx.take_launch_metrics();
  part.hc_slabs = std::move(slabs);
  part.hc_slabs_int8 = requant;
  part.hc_slab = std::move(storage);
}

void prefill_pair_pp(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s,
                     const loader::Q4LoadedModel& m, const loader::Q4DevicePart& part, Qwen4ExpBuffers& b,
                     bool two_cards, const std::array<Q4PfChunk, 2>& chunks, uint32_t n,
                     const std::function<void(uint32_t h, uint32_t l)>& before) {
  if (n == 0 || n > 2) throw std::runtime_error("runtime::qwen4exp::prefill_pair_pp: " + std::to_string(n) + " chunks");
  if (n == 2 && (!chunks[0].own || chunks[1].own || (chunks[0].ring == nullptr) != (chunks[1].ring == nullptr)))
    throw std::runtime_error("runtime::qwen4exp::prefill_pair_pp: the pair's first chunk keeps its own rows, the second "
                             "the scratch's, and both read the experts the same way");
  std::array<std::optional<Walk>, 2> w;
  for (uint32_t h = 0; h < n; ++h) {
    const Q4PfChunk& c = chunks[h];
    if (!c.runs.empty()) check_runs(c.runs);
    w[h].emplace(cx, kc, s, m, part, c.runs.empty() ? b : *c.runs[0].b, c.pos, c.C, c.injected, two_cards, c.mtp,
                 c.ctl, c.ids, nullptr, c.ring, c.own, c.taps, c.ple_stage, false, c.rows);
    if (!c.runs.empty()) w[h]->set_runs(c.runs, {});
    if (n == 2) w[h]->keep_moe_output();
  }
  for (uint32_t l = part.first; l < part.end; ++l)
    for (uint32_t h = 0; h < n; ++h) {
      if (before) before(h, l);
      if (l == part.first) w[h]->begin();   // the embedding rows into the scratch's x, read by this chunk's layer alone
      w[h]->pp_layer(l);
    }
  for (uint32_t h = 0; h < n; ++h) {
    if (before) before(h, part.end);
    w[h]->end();
  }
}

void prefill_pair_tp(const loader::Q4LoadedModel& m, const std::array<std::array<Q4TpChunk, 2>, kTpPfChunks>& chunks,
                     const uint32_t* pos, const uint32_t* C, uint32_t n,
                     const std::function<void(uint32_t h, uint32_t r, uint32_t u, bool ple)>& before) {
  if (n == 0 || n > kTpPfChunks)
    throw std::runtime_error("runtime::qwen4exp::prefill_pair_tp: " + std::to_string(n) + " chunks");
  std::array<std::array<std::optional<Walk>, 2>, kTpPfChunks> w;
  for (uint32_t h = 0; h < n; ++h)
    for (uint32_t r = 0; r < 2; ++r) {
      const Q4TpChunk& k = chunks[h][r];
      if (!k.tp || k.tp->rank != r)
        throw std::runtime_error("runtime::qwen4exp::prefill_pair_tp: chunk " + std::to_string(h) + ", card " +
                                 std::to_string(r));
      if (!k.runs.empty()) {
        check_runs(k.runs);
        if (k.rsplit) throw std::runtime_error("runtime::qwen4exp::prefill_pair_tp: a pass's rows are not split");
      }
      w[h][r].emplace(*k.cx, *k.kc, *k.s, m, *k.part, k.runs.empty() ? *k.b : *k.runs[0].b, pos[h], C[h], nullptr, false,
                      k.mtp, k.ctl, k.ids, k.tp, k.ring, nullptr, k.taps, k.ple_stage, k.rsplit);
      if (!k.runs.empty()) w[h][r]->set_runs(k.runs, {});
      if (k.rsplit != chunks[0][0].rsplit)
        throw std::runtime_error("runtime::qwen4exp::prefill_pair_tp: the row split is the whole set's or none's");
    }
  // From one host thread, a unit at a time (Q4TpChunk's rule): for unit u, chunk A then chunk B on each card,
  // each preceded by its wait for the chunk's crossing of unit u - 1 (appended after the peer's copy that signals it).
  const uint32_t units = chunks[0][0].tp->units;
  if (chunks[0][0].rsplit) {   // the stages (qwen4exp_prefill.h)
    const auto gated = [&](uint32_t h, uint32_t u) {
      for (uint32_t r = 0; r < 2; ++r) {
        if (u == 0)
          w[h][r]->tp_begin();
        else
          w[h][r]->tp_wait();
      }
      for (uint32_t r = 0; r < 2; ++r) w[h][r]->tp_pre(u);
      for (uint32_t r = 0; r < 2; ++r) {
        if (before) before(h, r, u, true);
        w[h][r]->tp_hc(u);
      }
    };
    const auto block = [&](uint32_t h, uint32_t u) {
      for (uint32_t r = 0; r < 2; ++r) {
        if (before) before(h, r, u, false);
        w[h][r]->tp_block(u);
      }
      for (uint32_t r = 0; r < 2; ++r) w[h][r]->tp_rest();
    };
    // chunk i's gated residual of unit u, then the block of chunk i - k (of unit u, or of u - 1 for the chunks past
    // i): a chunk's x crosses beside the next k gated residuals and k - 1 blocks, its partial beside the other chunks'
    // n - k; each layer's blocks stay in chunk order (its state), as do the PLE layer's gated residuals (its ring).
    // k 1: the partial (twice x's bytes) gets the longer wait
    const uint32_t k = n > 1 ? 1 : 0;
    for (uint32_t u = 0; u < units; ++u)
      for (uint32_t i = 0; i < n; ++i) {
        gated(i, u);
        if (i >= k)
          block(i - k, u);
        else if (u > 0)
          block(i + n - k, u - 1);
      }
    for (uint32_t i = n - k; i < n; ++i) block(i, units - 1);
  } else {
    for (uint32_t u = 0; u < units; ++u)
      for (uint32_t h = 0; h < n; ++h) {
        for (uint32_t r = 0; r < 2; ++r) {
          if (before) {
            before(h, r, u, true);
            before(h, r, u, false);
          }
          if (u == 0)
            w[h][r]->tp_begin();   // the embedding rows into the chunk's x, read by this chunk's unit 0 alone
          else
            w[h][r]->tp_wait();
          w[h][r]->tp_unit(u);
        }
        for (uint32_t r = 0; r < 2; ++r) w[h][r]->tp_rest();   // the row split's waits, after both copies
      }
  }
  for (uint32_t h = 0; h < n; ++h)
    for (uint32_t r = 0; r < 2; ++r) {
      if (before) before(h, r, units, false);
      w[h][r]->tp_wait();
      w[h][r]->tp_end();
    }
}

bool tp_rsplit_rows(uint32_t C) { return C >= 1024 && C % 512 == 0; }

namespace {
// The final mixer's down GEMV over the last row's xn -> b.down_f32 (M 1): q4_hc_down_i8 over the int8 form (at the
// model's shape set `sh`: b's descriptor is a tp card's under tp).
void final_mixer_down(prefill::Context& cx, prefill::KernelCache& kc, const l0::Mem& mixer,
                      const loader::Q4HcOffsets& o, Qwen4ExpBuffers& b, const kq::Q4Shapes& sh) {
  cx.launch(kc(kq::hc_down_i8_variant(1, false, false, sh), "q4_hc_down_i8"), o.down_n / 16, 1, 1,
            {PtrArg(at(mixer, o.down)), PtrArg(b.xn.ptr()), PtrArg(b.down_f32.ptr())});
}
}  // namespace

void prefill_head(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                  const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t last_row, const void* R_last,
                  const Q4PfOwnRows* own) {
  const model::Qwen4ExpDesc& d = m.desc;
  const auto row_of = [&](const l0::Mem& m, void* mine, size_t row) {
    return static_cast<const uint8_t*>(own ? mine : m.ptr()) + size_t(last_row) * row;
  };
  if (last_row >= s.rows) throw std::runtime_error("runtime::qwen4exp::prefill_head: last_row past the scratch's rows");
  if (own && d.dense() && !R_last)
    throw std::runtime_error("runtime::qwen4exp::prefill_head: a dense model's pair keeps its slice in its own rows");
  if (!part.final_mixer || !part.lm_head)
    throw std::runtime_error("runtime::qwen4exp::prefill_head: device " + std::to_string(part.device) + " holds no head");
  const loader::Q4HcOffsets o = loader::q4_hc_offsets(d, false);
  // decode's final mixer over the last row: combine _Y (M 1: the row's H, its pending y and inject weights; a dense
  // model's pending one is down's slice, _S1) -> b.xn; final_mixer_down -> b.down_f32; q4_hc_up_mix (M 1, no inject)
  // -> b.x. With the MTP head's pass the rows were materialised (R_last: nothing pending, combine _X - the same norm
  // over the same H).
  const kq::Q4Shapes& sh = kq::shapes(d);
  if (R_last)
    cx.launch(kc(kq::hc_combine_norm_variant(1, HcSrc::None, 0, true, sh), "q4_hc_combine_norm"), d.hc, 1, 1,
              {PtrArg(b.control.ptr()), PtrArg(R_last), PtrArg(R_last), PtrArg(b.inj.ptr()),
               PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  else if (d.dense())   // the last MLP's down left its one slice in the partials (fp32, pitch pf_ld(hidden)), not y
    cx.launch(kc(kq::hc_combine_norm_variant(1, HcSrc::Slices, 1, true, sh), "q4_hc_combine_norm"), d.hc, 1, 1,
              {PtrArg(b.control.ptr()), PtrArg(at(s.H, size_t(last_row) * d.hc_n() * 2)),
               PtrArg(at(s.partials, size_t(last_row) * pf_ld(d.hidden) * 4)), PtrArg(at(s.inj, size_t(last_row) * d.hc * 4)),
               PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  else
    cx.launch(kc(kq::hc_combine_norm_variant(1, HcSrc::Y, 0, true, sh), "q4_hc_combine_norm"), d.hc, 1, 1,
              {PtrArg(b.control.ptr()), PtrArg(row_of(s.H, own ? own->H : nullptr, size_t(d.hc_n()) * 2)),
               PtrArg(row_of(s.y, own ? own->y : nullptr, size_t(d.hidden) * 2)),
               PtrArg(row_of(s.inj, own ? own->inj : nullptr, size_t(d.hc) * 4)),
               PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  final_mixer_down(cx, kc, *part.final_mixer, o, b, sh);
  cx.launch(kc(kq::hc_up_mix_variant(1, false, true, sh), "q4_hc_up_mix"), d.hidden / 16, 1, 1,
            {PtrArg(b.control.ptr()), PtrArg(b.down_f32.ptr()), PtrArg(at(*part.final_mixer, o.up)), PtrArg(b.xn.ptr()),
             PtrArg(b.x.ptr()), PtrArg(b.inj.ptr())});
  const loader::DeviceWeight& lm = *part.lm_head;
  if (lm.kind == model::WeightKind::Int8) {
    cx.launch(kc(kernels::gemv_i8w_variant(1, lm.shape.K, lm.shape.N), "gemv_i8w"), lm.shape.N / kernels::kGemvI8wCols,
              1, 1, {PtrArg(lm.mem.ptr()), PtrArg(lm.scales->ptr()), PtrArg(b.x.ptr()), PtrArg(b.logits.ptr())});
  } else {
    const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(lm.shape.N);
    cx.launch(kc(kernels::gemv_bf16_variant(1, lm.shape.K, lm.shape.N, t), "gemv_bf16"), lm.shape.N / t.cols, 1, 1,
              {PtrArg(lm.mem.ptr()), PtrArg(b.x.ptr()), PtrArg(b.logits.ptr())});
  }
  cx.launch(kc(kq::argmax1_variant(1), "argmax_stage1"), kq::argmax_groups(), 1, 1,
            {PtrArg(b.logits.ptr()), PtrArg(b.argmax_part.ptr())});
  cx.launch(kc(kq::argmax2_variant(), "argmax_stage2"), 1, 1, 1, {PtrArg(b.control.ptr()), PtrArg(b.argmax_part.ptr())});
  prefill::profile_wait(cx, Phase::kHead);
}

void prefill_head_tp(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                     const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t last_row, const float* fold,
                     uint32_t rows, uint32_t rank, const model::Qwen4ExpDesc& card, const void* H, const void* inj,
                     const void* R_last) {
  const model::Qwen4ExpDesc& d = m.desc;
  if (last_row >= rows || rows > s.rows) throw std::runtime_error("runtime::qwen4exp::prefill_head_tp: last_row past the scratch's rows");
  if (!part.final_mixer || !part.lm_head || part.lm_head->kind != model::WeightKind::Int8 ||
      part.lm_head->shape.N != card.vocab)
    throw std::runtime_error("runtime::qwen4exp::prefill_head_tp: card " + std::to_string(rank) +
                             " holds no final mixer or no int8 vocabulary half of lm_head");
  if (b.partials.size() < size_t(2) * d.hidden * 4)
    throw std::runtime_error("runtime::qwen4exp::prefill_head_tp: the card's partials do not hold two rows");
  const loader::Q4HcOffsets o = loader::q4_hc_offsets(d, false);
  // the last row of both slices side by side: combine _B2 at M = 1 reads [2][1][2560] (the last unit is a MoE block:
  // its bf16 partials)
  const size_t row = size_t(d.hidden) * 2;
  if (R_last) {   // the head's card: the materialised row, nothing pending
    cx.launch(kc(kq::hc_combine_norm_variant(1, HcSrc::None, 0, true, kq::shapes(d)), "q4_hc_combine_norm"), d.hc, 1, 1,
              {PtrArg(b.control.ptr()), PtrArg(R_last), PtrArg(R_last), PtrArg(b.inj.ptr()),
               PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  } else {
  for (uint32_t q = 0; q < 2; ++q)
    cx.copy(static_cast<uint8_t*>(b.partials.ptr()) + q * row,
            reinterpret_cast<const uint16_t*>(fold) + (size_t(q) * rows + last_row) * d.hidden, row);
  cx.launch(kc(kq::tp_head_fold_variant(kq::shapes(d)), "q4_hc_combine_norm"), d.hc, 1, 1,
            {PtrArg(b.control.ptr()), PtrArg(static_cast<const uint8_t*>(H ? H : s.H.ptr()) + size_t(last_row) * d.hc_n() * 2),
             PtrArg(b.partials.ptr()),
             PtrArg(static_cast<const uint8_t*>(inj ? inj : s.inj.ptr()) + size_t(last_row) * d.hc * 4),
             PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  }
  final_mixer_down(cx, kc, *part.final_mixer, o, b, kq::shapes(d));
  cx.launch(kc(kq::hc_up_mix_variant(1, false, true, kq::shapes(d)), "q4_hc_up_mix"), d.hidden / 16, 1, 1,
            {PtrArg(b.control.ptr()), PtrArg(b.down_f32.ptr()), PtrArg(at(*part.final_mixer, o.up)), PtrArg(b.xn.ptr()),
             PtrArg(b.x.ptr()), PtrArg(b.inj.ptr())});
  const loader::DeviceWeight& lm = *part.lm_head;
  cx.launch(kc(kernels::gemv_i8w_variant(1, lm.shape.K, lm.shape.N), "gemv_i8w"), lm.shape.N / kernels::kGemvI8wCols, 1, 1,
            {PtrArg(lm.mem.ptr()), PtrArg(lm.scales->ptr()), PtrArg(b.x.ptr()), PtrArg(b.logits.ptr())});
  // decode's tp head: the card's vocabulary half, its best global id and value into Control (the host merges)
  const std::string v = kernels::tp_argmax_variant(1, card.vocab, card.vocab_used, rank * card.vocab);
  cx.launch(kc(v, "tp_argmax_stage1"), (card.vocab + kq::kArgmaxChunk - 1) / kq::kArgmaxChunk, 1, 1,
            {PtrArg(b.logits.ptr()), PtrArg(b.argmax_part.ptr())});
  cx.launch(kc(v, "tp_argmax_stage2"), 1, 1, 1, {PtrArg(b.control.ptr()), PtrArg(b.argmax_part.ptr())});
  prefill::profile_wait(cx, Phase::kHead);
}

std::unique_ptr<prefill::Int8State> prepare_pf_int8(l0::Context& ctx, prefill::Context& cx, prefill::KernelCache& kc,
                                                    const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& card,
                                                    uint32_t rows) {
  auto q = std::make_unique<prefill::Int8State>(ctx, pf_int8_max_k(card), rows);
  for (uint32_t l = part.first; l < part.end; ++l) {
    const loader::Q4Layer& L = part.layer(l);
    const loader::DeviceWeight* ws[2] = {card.is_qsa(l) ? L.qsa_qkvg.get() : L.gdn_qkvz.get(),
                                         card.is_qsa(l) ? L.qsa_o.get() : L.gdn_out.get()};
    for (const loader::DeviceWeight* w : ws) {
      require(w && w->kind == model::WeightKind::Int4 && w->shape.layout == 0,
              "layer " + std::to_string(l) + "'s dense linears are not int4 layout 0: the int8 prompt pass rotates "
              "those only");
      q->scales(cx, kc, *w);
    }
  }
  return q;
}

Q4PfRingState::Q4PfRingState(l0::Context& c, const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& card)
    : ctx(c) {
  const uint32_t n = part.end - part.first;
  E = card.experts;
  gu = loader::q4_gate_up_block_bytes(card);
  dn = loader::q4_down_block_bytes(card);
  std::vector<uint64_t> t(size_t(n) * 2 * E);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(t.data(), part.layers[0].expert_row, t.size() * 8);   // the table is one allocation, layer-major
  mirror.assign(n, nullptr);
  mirror_bytes.assign(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    const loader::Q4Layer& L = part.layers[i];
    require(L.expert_row == static_cast<const uint8_t*>(part.layers[0].expert_row) + size_t(i) * 2 * E * 8,
            "the expert table's rows are not one layer-major allocation");
    if (!L.mirror) continue;
    mirror[i] = L.mirror->ptr();
    mirror_bytes[i] = L.mirror->size();
    buffer = std::max(buffer, mirror_bytes[i]);
  }
  if (buffer > 0)
    for (auto& b : stage) b = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, buffer);
  for (uint32_t L = 0; L < 5; ++L) plan(L, t);   // no lend yet: every level the load's table
  rows = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, t.size() * 8);
  imm.copy(rows->ptr(), rows_at[0].data(), t.size() * 8);
  ev = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 2 * n);
  const std::vector<l0::CopyEngine> ce = ctx.copy_engines();
  ze_command_queue_desc_t qd{};
  qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qd.ordinal = ce.empty() ? 0 : ce[0].ordinal;   // no copy-only engine: the compute group (correct, no overlap)
  qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ZE_CHECK(zeCommandListCreateImmediate(ctx.handle(), ctx.device(), &qd, &list));
}
// The level's staged rows over `t`: each layer's blocks the table reads from its mirror, in mirror order, moved into
// the buffer (it holds the whole mirror); the contiguous ones copied as one run.
void Q4PfRingState::plan(uint32_t lv, std::vector<uint64_t> t) {
  std::vector<std::vector<Q4PfRingSeg>>& segs = segs_at[lv];
  segs.assign(mirror.size(), {});
  for (uint32_t i = 0; i < mirror.size(); ++i) {
    if (!mirror[i]) continue;
    const uint64_t base = reinterpret_cast<uint64_t>(mirror[i]), to = reinterpret_cast<uint64_t>(stage[i & 1]->ptr());
    std::vector<std::pair<uint64_t, uint32_t>> host;   // each block read from the mirror: its address and table index
    for (uint32_t e = 0; e < 2 * E; ++e) {
      const uint64_t a = t[size_t(i) * 2 * E + e];
      if (a >= base && a + (e < E ? gu : dn) <= base + mirror_bytes[i]) host.push_back({a, e});
    }
    std::sort(host.begin(), host.end());
    size_t off = 0;
    for (const auto& [a, e] : host) {
      const size_t b = e < E ? gu : dn;
      contract_assert(off + b <= buffer);   // a layer's mirror fits a stage
      if (!segs[i].empty() && reinterpret_cast<uint64_t>(segs[i].back().src) + segs[i].back().bytes == a)
        segs[i].back().bytes += b;
      else
        segs[i].push_back({reinterpret_cast<const void*>(a), off, b});
      t[size_t(i) * 2 * E + e] = to + off;
      off += b;
    }
  }
  rows_at[lv] = std::move(t);
}
void Q4PfRingState::plan_levels(const std::array<std::vector<uint64_t>, 5>& at) {
  for (uint32_t L = 0; L < 5; ++L) plan(L, at[L]);
  level = 5;   // the device's rows are the load's: the next use_level writes its level's
}
void Q4PfRingState::use_level(uint32_t lv) {
  if (lv == level) return;
  l0::CmdList::immediate(ctx).copy(rows->ptr(), rows_at[lv].data(), rows_at[lv].size() * 8);
  level = lv;
}
Q4PfRingState::~Q4PfRingState() {
  if (list) {
    zeCommandListHostSynchronize(list, UINT64_MAX);
    zeCommandListDestroy(list);
  }
}
Q4PfRing Q4PfRingState::view(bool issue_first, bool issue_rest, bool deferred) {
  Q4PfRing r;
  if (deferred) r.defer = &defer;
  if (issue_first) defer.clear();   // a set's walk consumes its own pieces: none left but a failed walk's
  r.stage[0] = stage[0] ? stage[0]->ptr() : nullptr;
  r.stage[1] = stage[1] ? stage[1]->ptr() : nullptr;
  r.rows = rows->as<uint8_t>();
  r.segs = segs_at[level < 5 ? level : 0].data();
  r.list = list;
  r.ev = ev.get();
  r.issue_first = issue_first;
  r.issue_rest = issue_rest;
  return r;
}
void Q4PfRingState::reset() {
  for (uint32_t i = 0; i < ev->size(); ++i) ev->host_reset(i);
}
void Q4PfRingState::read_all() {
  use_level(0);
  for (size_t i = 0; i < segs_at[0].size(); ++i)
    for (const Q4PfRingSeg& g : segs_at[0][i])
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, static_cast<uint8_t*>(stage[i & 1u]->ptr()) + g.off, g.src, g.bytes,
                                             nullptr, 0, nullptr));
}
std::unique_ptr<Q4PfRingState> make_pf_ring(l0::Context& ctx, const loader::Q4DevicePart& part,
                                            const model::Qwen4ExpDesc& card) {
  for (const loader::Q4Layer& L : part.layers)   // the table form (planned with the ring's bytes), any tier
    if (L.expert_row) return std::make_unique<Q4PfRingState>(ctx, part, card);
  return nullptr;
}

Q4LendState::Q4LendState(l0::Context& c, const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& card,
                         const ExpertTier& tier, const std::vector<Region>& regions, ze_command_list_handle_t l)
    : ctx(c), list(l) {
  const uint32_t n = part.end - part.first, E = card.experts;
  table = part.layers[0].expert_row;
  std::vector<uint64_t>& orig = at[0];
  orig.resize(size_t(n) * 2 * E);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(orig.data(), table, orig.size() * 8);
  ev = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 2);
  for (auto& t : at) t = orig;
  cur_ = orig;
  tier_ = &tier;
  first_ = part.first;
  layers_ = n;
  E_ = E;
  placed_.assign(size_t(n) * E, 0);
  if (tier.rank.empty()) return;
  const size_t gu = loader::q4_gate_up_block_bytes(card), dn = loader::q4_down_block_bytes(card);
  gu_ = gu;
  dn_ = dn;
  size_t r = 0, off = 0;   // the region and the offset in it the next block goes to
  uint8_t cls = 3;         // the expert's class so far: the lowest of its blocks' regions
  const auto place = [&](size_t bytes) -> void* {
    while (r < regions.size() && off + bytes > regions[r].bytes) {
      ++r;
      off = 0;
    }
    if (r == regions.size()) return nullptr;
    void* p = static_cast<uint8_t*>(regions[r].ptr) + off;
    off += (bytes + 255) / 256 * 256;
    cls = std::min<uint8_t>(cls, regions[r].far ? 3 : regions[r].tail ? 2 : regions[r].keep ? 1 : 0);
    return p;
  };
  std::vector<uint32_t> next(n, 0);   // each layer's position in its rank
  for (bool any = true; any;) {
    any = false;
    for (uint32_t i = 0; i < n; ++i) {
      const uint16_t* rk = tier.rank.data() + size_t(part.first + i) * E;
      while (next[i] < E && tier.resident(part.first + i, rk[next[i]])) ++next[i];
      if (next[i] == E) continue;
      const uint32_t e = rk[next[i]++];
      const size_t a = size_t(i) * 2 * E + e, b = a + E;   // its gate||up and down rows
      cls = 3;
      void* pg = place(gu);
      void* pd = pg ? place(dn) : nullptr;
      if (!pd) {   // the scratch is full
        any = false;
        break;
      }
      copies.push_back({pg, reinterpret_cast<const void*>(orig[a]), gu, cls});
      copies.push_back({pd, reinterpret_cast<const void*>(orig[b]), dn, cls});
      placed_[size_t(i) * E + e] = 1;
      for (uint32_t L = 4 - cls; L < 5; ++L) {   // the levels that hold this class
        at[L][a] = reinterpret_cast<uint64_t>(pg);
        at[L][b] = reinterpret_cast<uint64_t>(pd);
      }
      ++n_;
      k_ += cls >= 1;
      t_ += cls >= 2;
      f_ += cls == 3;
      any = true;
    }
  }
}
void Q4LendState::append_batch() {
  const uint32_t slot = (head_ + inflight_) % 2;
  ev->host_reset(slot);
  size_t bytes = 0;
  for (; next_ < copies.size() && bytes < kLendBatchBytes; ++next_) {
    const Copy& c = copies[next_];
    if (c.cls >= 4 - level_) continue;   // in place: the table's level holds it
    ZE_CHECK(zeCommandListAppendMemoryCopy(list, c.dst, c.src, c.bytes, nullptr, 0, nullptr));
    bytes += c.bytes;
  }
  ZE_CHECK(zeCommandListAppendBarrier(list, ev->handle(slot), 0, nullptr));
  ++inflight_;
}
void Q4LendState::set_level(uint32_t level) {
  level_ = level;
  write_table();
}
void Q4LendState::write_table() {
  cur_ = at[level_];
  for (const Group& g : reqs_)
    if (g.lent)
      for (const auto& [i, v] : g.rows) cur_[i] = v;
  l0::CmdList::immediate(ctx).copy(table, cur_.data(), cur_.size() * 8);
}
uint32_t Q4LendState::add_request(const std::vector<Region>& regions) {
  Group g;
  if (!tier_->rank.empty()) {
    size_t r = 0, off = 0;
    const auto place = [&](size_t bytes) -> void* {
      while (r < regions.size() && off + bytes > regions[r].bytes) {
        ++r;
        off = 0;
      }
      if (r == regions.size()) return nullptr;
      void* p = static_cast<uint8_t*>(regions[r].ptr) + off;
      off += (bytes + 255) / 256 * 256;
      return p;
    };
    std::vector<uint32_t> next(layers_, 0);   // each layer's position in its rank, layers in turn (the scratch's walk)
    for (bool any = true; any;) {
      any = false;
      for (uint32_t i = 0; i < layers_; ++i) {
        const uint16_t* rk = tier_->rank.data() + size_t(first_ + i) * E_;
        while (next[i] < E_ && (tier_->resident(first_ + i, rk[next[i]]) || placed_[size_t(i) * E_ + rk[next[i]]]))
          ++next[i];
        if (next[i] == E_) continue;
        const uint32_t e = rk[next[i]];
        void* pg = place(gu_);
        void* pd = pg ? place(dn_) : nullptr;
        if (!pd) {   // the request's buffers are full
          any = false;
          break;
        }
        const size_t a = size_t(i) * 2 * E_ + e, b = a + E_;
        g.copies.push_back({pg, reinterpret_cast<const void*>(at[0][a]), gu_, 0});
        g.copies.push_back({pd, reinterpret_cast<const void*>(at[0][b]), dn_, 0});
        g.rows.push_back({a, reinterpret_cast<uint64_t>(pg)});
        g.rows.push_back({b, reinterpret_cast<uint64_t>(pd)});
        placed_[size_t(i) * E_ + e] = 1;
        ++next[i];
        any = true;
      }
    }
  }
  reqs_.push_back(std::move(g));
  return uint32_t(reqs_.size() - 1);
}
void Q4LendState::lend_request(uint32_t g) {
  Group& q = reqs_.at(g);
  if (q.lent || q.copies.empty()) return;
  for (const Copy& c : q.copies) ZE_CHECK(zeCommandListAppendMemoryCopy(list, c.dst, c.src, c.bytes, nullptr, 0, nullptr));
  ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
  q.lent = true;
  write_table();
}
void Q4LendState::reclaim_request(uint32_t g) {
  Group& q = reqs_.at(g);
  if (!q.lent) return;
  q.lent = false;
  write_table();
}
void Q4LendState::fill() {
  if (copies.empty() || filling_ || level_ == 4) return;
  next_ = 0;
  head_ = inflight_ = 0;
  append_batch();
  if (next_ < copies.size()) append_batch();
  filling_ = true;
}
void Q4LendState::fill_now() {
  if (copies.empty() || filling_ || level_ == 4) return;
  for (const Copy& c : copies)
    if (c.cls < 4 - level_) ZE_CHECK(zeCommandListAppendMemoryCopy(list, c.dst, c.src, c.bytes, nullptr, 0, nullptr));
  ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
  set_level(4);
}
bool Q4LendState::ready() const { return filling_ && inflight_ > 0 && ev->signalled(head_); }
void Q4LendState::lend() {
  while (ready()) {   // each landed batch: the next on the list
    head_ = (head_ + 1) % 2;
    --inflight_;
    if (next_ < copies.size()) append_batch();
  }
  if (!filling_ || inflight_ > 0) return;
  filling_ = false;
  set_level(4);
}
void Q4LendState::reclaim(bool staged, uint32_t walk) {
  // the most a prefill of this kind leaves lent
  const uint32_t cap = walk > kPfCWide ? 0 : walk > kPfC ? 1 : staged ? 2 : 3;
  if (filling_) {   // the batches in flight land first: the table still holds the level the fill began from
    ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
    filling_ = false;
    inflight_ = 0;
    // the copies are placed by class, highest first: the ones level `cap` holds are in place once the fill passed them
    size_t need = 0;
    while (need < copies.size() && copies[need].cls >= 4 - cap) ++need;
    if (cap > level_ && need > 0 && next_ >= need) set_level(cap);
  }
  if (level_ > cap) set_level(cap);
}
const std::vector<uint64_t>& Q4LendState::rows() const { return cur_; }

std::vector<Q4LendState::Region> lend_regions(const Qwen4ExpPrefillScratch& s, const Q4PfRingState* ring) {
  std::vector<Q4LendState::Region> r;
  if (ring && ring->buffer > 0)
    for (const auto& b : ring->stage) r.push_back({b->ptr(), b->size(), true});
  r.push_back({s.w.ptr(), s.w.size(), true});
  for (const l0::Mem* m : {&s.xg, &s.h, &s.partials, &s.slab, &s.gdn, &s.o, &s.q16, &s.attn_out, &s.idx_f32, &s.xn,
                           &s.x, &s.down_f32, &s.y})
    r.push_back({m->ptr(), m->size()});
  return r;
}

std::vector<Q4LendState::Region> lend_tail_regions(const std::vector<Q4WalkBytes>& bufs,
                                                   std::vector<Q4LendState::Region> base) {
  const auto page = [](size_t b) { return (b + 4095) & ~size_t(4095); };
  std::vector<Q4LendState::Region> r;
  for (const Q4WalkBytes& w : bufs)
    if (w.m->size() > page(w.wide))
      r.push_back({static_cast<uint8_t*>(w.m->ptr()) + page(w.wide), w.m->size() - page(w.wide), false, false, true});
  for (const Q4WalkBytes& w : bufs) {
    const size_t to = std::min(w.m->size(), page(w.wide));
    if (to > page(w.narrow)) r.push_back({static_cast<uint8_t*>(w.m->ptr()) + page(w.narrow), to - page(w.narrow), false, true});
  }
  for (Q4LendState::Region g : base) {
    for (const Q4WalkBytes& w : bufs)
      if (w.m->ptr() == g.ptr) g.bytes = std::min(g.bytes, w.narrow);
    r.push_back(g);
  }
  return r;
}

bool q4_project_wide(TapDrafter& d, prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s,
                     const model::Qwen4ExpDesc& card, uint32_t max_len, uint32_t rows, const void* taps, uint32_t pos,
                     uint32_t n) {
  const PrefillSizes z = prefill_sizes(card, max_len, rows);
  return d.project_wide(cx, kc,
                        TapDrafter::WideScratch{s.partials.ptr(), z.partials, s.x.ptr(), z.x, s.slab.ptr(), z.slab,
                                                prefill::pad256(n)},
                        taps, pos, n);
}

}  // namespace runtime::qwen4exp
