#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "loader/loader.h"
#include "runtime/buffers.h"
#include "runtime/capture.h"
#include "runtime/control.h"
#include "runtime/memory_plan.h"
#include "runtime/pipeline_plan.h"
#include "runtime/prefill_backend.h"
#include "runtime/tap_drafter.h"

// decode with the model's layers split over two B70s (`b70-decode --parallel pp`).
//
//   device 0  embedding, layers [0, s), their GDN state / conv ring / KV, decode list 0
//   device 1  layers [s, L), their state, final norm, lm_head, argmax, decode list 1
//
// One token is one replay of each list. The host submits list 0 and list 1 back to back
// and waits on device 1's fence (then device 0's, already done): list 0 ends with the
// hand-off out, list 1 starts with the hand-off in (runtime::build_stage, capture.h), so the
// two devices order themselves - no host round trip between them. The hand-off is done with
// copies into device 1's memory and a cross-device event - or, on the host route
// (PipelineOptions::host_landing, cards without peer access), copies into pinned host memory that device 1's list
// copies in after the same event.
//
// **The token's way back.** argmax_stage2 on device 1 writes the
// sampled id and advances `pos` in device 1's Control. After the fence the host copies
// device 1's 128-byte Control block into device 0's (both are shared allocations the host
// reads anyway - Engine::generate reads cur_token after every fence). That is the one host
// action per token beyond the fence wait the single-card engine already has; no extra wait,
// no extra submission. A host sampler writes its id with set_token(), into BOTH blocks.
//
// **pos in step.** Device 0's kernels read pos / n_active / cur_token from
// device 0's Control, device 1's from device 1's; nothing on device 0 writes its block. So
// the two blocks are equal at every step boundary: reset() zeroes both, ingest/generate set
// n_active and cur_token in both, every step ends with the mirror, load_state() sets pos in
// both. tests/runtime/pp_decode_test.cc checks the equality after every phase.
//
// **Bounded (P4).** Every fence wait is bounded (PipelineOptions::timeout_ms). A failed
// hand-off throws, names what did not arrive, releases a list still waiting on the copy event
// (host-signals it so the queue drains), and marks the engine: every later step throws until
// reset().
//
// **Prefill** - prefill() below: the chunk pipeline of
// runtime/pipeline_prefill_plan.h. Each device has its own prefill context (immediate list,
// kernel cache, PrefillScratch, Int8State); device 0 runs a chunk's layers [0, s) and hands
// its rows into one of two landing slots on device 1, device 1 runs layers [s, L) on them
// while device 0 starts the next chunk. Defined in b70_prefill_host
// (runtime/prefill/pipeline_prefill.cc), as Engine::prefill is, so a decode-only binary
// links no prefill symbol: this class reaches that half only through PipelinePrefillBase's
// virtual calls.
//
// Not here: the residual tap, profiling. Snapshots ARE here, in the single-card
// host layout, so a snapshot moves between --parallel 1 and 2 unchanged.
//
// **MTP across the split** - draft() / verify() / commit() below, Engine's
// contract. The head, its buffers and its draft lists live on device 1 with lm_head, and
// device 1 holds a replica of the embedding for them (runtime/pipeline_place.h). A verify at
// M = k + 1 rows is one replay of each device's verify list (runtime::build_stage_verify:
// the stage's layers at M rows with the per-row GDN slots, M rows handed off together, the
// head's KV fill on device 1); a draft is a replay of device 1's draft list alone. gdn_live
// and pos move on BOTH Control blocks at commit, as pos does after every step. With MTP on,
// ingest() and generate() run verify(0) + commit(0) per id (Engine's mtp_step1), and
// prefill() fills the head's KV on device 1 after each chunk's layers (step_mtp_kv). The
// snapshots carry the head's hidden row and KV layer in Engine's MTP layouts.
//
// **A DFlash drafter across the split (`--spec dflash --parallel pp`)** - Engine's DFlash drafter contract on two
// cards. The drafter (runtime/tap_drafter.h) lives on device 1 with lm_head and the embedding replica its draft list
// gathers; each device holds the verify slots of its own GDN layers for 8 slots (pp_gdn_spec_bytes(d, gdn, 8)), and
// its verify lists at M = 1 .. max_k + 1 (build_stage_verify_taps) copy the taps of the sites it walks into the
// drafter's tap buffer - device 0's straight into device 1's memory, before its hand-off.
// verify(k) is a replay of each device's tap list; commit(j, t) moves gdn_live (mod 8) and pos on both and replays
// the drafter's projection of rows 0..j on device 1; draft_tap(k, T, seed) replays the draft list on device 1. With
// a drafter, ingest() and generate() run verify(0) + commit(0) per id (pos 0 included), prefill() taps the prompt's
// last window() positions on both devices into a per-chunk staging on device 1 and projects each chunk's rows there
// once both devices have finished it, and the snapshots carry the ring after the state (Engine's layout).
namespace runtime {

struct PipelineOptions {
  uint32_t timeout_ms = 30000;      // one step's fence wait; a Qwen3.8 step is ~36 ms
  // one prefill wait's bound - the host waits for a device to finish a chunk it
  // appended up to two chunks earlier. A one-card 2048-row chunk is ~1 s at 4k and a few s
  // near 256k (derived from the benchmark record's pp rows); the bound is for a hang, not a
  // slow chunk.
  uint32_t prefill_timeout_ms = 120000;
  // a TEST hook (pp_prefill_fail_test's back-pressure case): every device-1 chunk
  // first waits on an event a host thread signals this many ms after the chunk is appended,
  // so device 1 is artificially slow and device 0 must wait for its slots. 0: off. Also
  // set_prefill_hold_ms() between prefills.
  uint32_t prefill_hold_ms = 0;
  // The host route, for two cards that cannot access each other's memory: every crossing goes in two copies through
  // pinned host memory both cards reach - the hand-off's landing (decode and the prompt pass), and beside a drafter
  // device 0's taps - instead of device 0 writing device 1's VRAM. Each copy follows its event, as on the peer route.
  bool host_landing = false;
};

// the prefill half's state (both prefill contexts, scratches, the landing slots,
// the events), built by prepare_prefill() in b70_prefill_host. PipelineEngine (b70_runtime)
// only settles, zeroes, measures and destroys it - through these virtual calls, so this
// archive names no prefill symbol (Engine's PrefillEngine rule, by another means: reset()
// must reach it).
struct PipelinePrefillBase {
  virtual ~PipelinePrefillBase() = default;
  // Releases a list waiting on a hand-off that will not come and waits (bounded) for both
  // prefill lists to go idle: true when they did.
  virtual bool settle(uint32_t timeout_ms) = 0;
  // The prefill hand-off's state back to a fresh session's: events reset.
  virtual void zero() = 0;
  // Its device bytes, in memory_line()'s components (prefill scratch, int8, decode state).
  virtual MemoryComponents memory(uint32_t dev) const = 0;
  // the chunk cap both devices' per-chunk buffers were sized for.
  virtual uint32_t chunk_cap() const = 0;
};

// The hand-off buffers (pipeline_plan.h: pp_landing_layout).
struct PipelineLink {
  // `host` (PipelineOptions::host_landing): the landing in pinned host memory instead of device 1's VRAM.
  PipelineLink(l0::Context& d0, l0::Context& d1, const model::ModelDesc& d, bool host = false);
  // from a layout (pp_landing_layout(resid_bytes, sumsq_bytes)) - Kolibri-1's engine,
  // which has no ModelDesc. The form above delegates to this one.
  PipelineLink(l0::Context& d0, l0::Context& d1, const PpLandingLayout& layout, bool host = false);
  PpLandingLayout layout;
  l0::Mem landing;      // device 1 (the host route: pinned host memory), written only by device 0
  std::unique_ptr<l0::SyncEvent> event;
  // The host route beside a drafter: device 0's taps, the drafter's tap buffer's layout ([kM][taps][hidden]); device
  // 1's verify list copies device 0's columns into the drafter's buffer after the hand-off in (StageLink::tap_stage).
  [[=gs::Outside("pinned host memory: outside the device plan")]]
  std::unique_ptr<l0::Mem> tap_stage;
  StageLink binding() const;
  size_t bytes(uint32_t device) const;
  // Zeroes the landing buffer; resets the event.
  void zero(l0::CmdList& imm1);   // device 1's immediate list
};
static_assert(gs::buffers_problem<l0::Mem, PipelineLink, LinkSizes>().empty(),
              gs::buffers_problem<l0::Mem, PipelineLink, LinkSizes>());

class PipelineEngine {
 public:
  // `stages` is runtime::place_stages()'s pair (device 0's model, device 1's), both loaded at
  // `max_len`. `d1` is a view of `d0`'s context. Throws when device 0 cannot access device
  // 1's memory (zeDeviceCanAccessPeer) - the hand-off writes it - unless opt.host_landing.
  // `drafter`: a tap drafter on device 1 (its buffers at max_len), borrowed - it must outlive the engine;
  // not with the MTP head; needs device 1's stage model holding the embedding replica
  // (place_stages(..., drafter = true)). Attach it afterwards: drafter->attach_target(context(1), model(1),
  // buffers(1).control, max_len).
  PipelineEngine(l0::Context& d0, l0::Context& d1, std::vector<loader::LoadedModel> stages,
                 uint32_t max_len, const PipelineOptions& opt = {},
                 KvCache kv = default_kv_cache(), TapDrafter* drafter = nullptr);
  ~PipelineEngine();
  PipelineEngine(const PipelineEngine&) = delete;
  PipelineEngine& operator=(const PipelineEngine&) = delete;

  // Engine's contract, on both devices: zeroes both persistent groups (both Controls) and
  // the hand-off buffers; clears a failed hand-off.
  void reset();
  void ingest(const std::vector<uint32_t>& ids);
  std::vector<uint32_t> generate(uint32_t n, const std::function<void(uint32_t)>& on_token = {});
  // The pending id, written where both devices read it.
  void set_token(uint32_t id);
  double last_tok_per_s() const { return last_tok_per_s_; }
  double last_gen_ms() const { return last_gen_ms_; }
  double last_fence_ms() const { return last_fence_ms_; }

  uint32_t pos() const;
  uint32_t max_len() const { return max_len_; }
  uint32_t split() const { return stage(0).last; }
  const PpStage& stage(uint32_t dev) const;
  KvCache kv_cache() const { return kv_; }
  const CapturedStep& step(uint32_t dev) const;
  DecodeBuffers& buffers(uint32_t dev);
  const Control& control(uint32_t dev) const;
  const loader::LoadedModel& model(uint32_t dev) const;
  l0::Context& context(uint32_t dev) const;

  // in Engine's host layouts exactly: save_state is every GDN layer's state then
  // every conv ring - device 0's slices then device 1's, which IS the single-card order -
  // and save_kv per tensor (K, V) every layer's rows [then at int8 every layer's scales],
  // device 0's layers first (runtime::pp_kv_runs). MTP on: the state is the LIVE
  // verify slot of each device's layers, then the head's hidden row h_{pos-1} last, and the
  // KV has the head's layer after the last FA layer - Engine's MTP layouts. load_state sets
  // pos in both Controls (and gdn_live 0).
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t n_pos) const;
  void save_state(void* host) const;
  void load_state(const void* host, uint32_t pos);
  void save_kv(uint32_t begin, uint32_t end, void* host) const;
  void load_kv(uint32_t begin, uint32_t end, const void* host);

  // Device 1's logits row 0 after the last step (fp32 [kVocab]) - P1's comparison.
  std::vector<float> read_logits() const;

  // --- MTP across the split (Engine's contract, engine.h) ---------------
  //
  // On iff device 1's stage model carries the head (place_stages of a model loaded with
  // mtp = true). Off, nothing below allocates and every call throws.
  //   draft(k, pick)   device 1's draft lists i = 0..k-1 from (h_{pos-1}, the pending id);
  //                    d_i into draft_ids() and cur_token[1 + i] of BOTH Control blocks.
  //   verify(k)        both devices' verify lists at M = k + 1 (bounded, as a step); row r's
  //                    argmax in verify_ids()[r], its logits in device 1's logits row r.
  //   commit(j, t)     gdn_live += j and pos = n + j + 1 on both devices, hh row 1 + j -> 0
  //                    on device 1, t pending.
  static constexpr uint32_t kMaxDraft = MtpBuffers::kMaxK;   // 3
  bool mtp() const;
  uint32_t max_verify_k() const;
  void draft(uint32_t k, const std::function<uint32_t(uint32_t i)>& pick = {});
  const std::vector<uint32_t>& draft_ids() const { return draft_ids_; }
  void verify(uint32_t k);
  const uint32_t* verify_ids() const;
  void commit(uint32_t j, uint32_t next_token);
  const CapturedStep& verify_step(uint32_t dev, uint32_t M) const;
  // the key count (pos + 1) from which verify() at M submits the deep lists (DPAS bound), or
  // kDpasNever (runtime/verify_attn.h's verify_attn_deep_from at this engine's KV form).
  uint32_t verify_deep_from(uint32_t M) const;
  const CapturedStep& draft_step(uint32_t i) const;
  MtpBuffers* mtp_buffers();   // device 1's, null when MTP is off

  // --- a tap drafter across the split (see the header) ---------------------------
  bool has_drafter() const { return drafter_ != nullptr; }
  TapDrafter* tap_drafter() const { return drafter_; }
  // The deepest k verify() takes: kMaxDraft with the head, the drafter's max_k(), 0 otherwise.
  uint32_t max_draft() const;
  // The drafter's block of k drafts at pos into both devices' cur_token[1..k] (device 1's list writes them; the host
  // mirrors them onto device 0) - greedy at temperature 0, else Gumbel at `temperature` with `seed`. k must be
  // 1 .. max_verify_k(). Returns the readback (the drafts, the candidates and their scores - the sparse q).
  const dflash::DFlashDraftOut& draft_tap(uint32_t k, float temperature, uint64_t seed);
  bool tap_samples() const { return drafter_ && drafter_->samples(); }
  uint64_t drafter_key() const { return drafter_ ? drafter_->key() : 0; }

  // --- the server's host reads (b70-serve --parallel pp, cli/pipeline_serve_adapter.h) ---
  //
  // The pending id (device 1's Control, mirrored on device 0 at every step boundary).
  uint32_t pending() const;
  // d_{i+1} as the next verify's input row 1 + i, on both devices (a host-proposed draft:
  // lookup, or a sampled draft overriding the on-card argmax).
  void set_draft_input(uint32_t i, uint32_t id);
  // Rows [0, rows) of device 1's logits (the last step's row 0, or a verify's k + 1 rows) /
  // the head's draft logits row i, fp32 [kVocab] each, into `host` (any host memory; the
  // pinned host_rows() buffer is the fast one).
  void read_logits_into(float* host, uint32_t rows = 1) const;
  void read_draft_logits_into(float* host, uint32_t i) const;
  // `floats` of pinned host memory (device 1's context), allocated on the first call and
  // kept: the sampler's readback rows (pageable costs 2.5x).
  float* host_rows(size_t floats);

  // memory line per device ("memory, device 0: model ..., total ... of ...").
  MemoryComponents memory_use(uint32_t dev) const;
  std::string memory_line(uint32_t dev) const;

  // P4's test hook: the next step submits device 1's list only - a hand-off that never
  // arrives. The step must throw within the bounds, never hang. And the next
  // prefill's first chunk is not handed over (device 0 neither copies nor signals it).
  void drop_next_handoff() { drop_next_ = true; }

  // --- prefill across the two cards ------------------------------------------
  //
  // Engine::prefill's contract, on two devices (runtime/pipeline_prefill_plan.h has the
  // order): `ids` in chunks of at most `chunk` (0 = prefill_chunk_cap()) from the current
  // pos, the same chunks one card cuts; on return pos == old pos + ids.size() in both
  // Controls and cur_token[0] is the first generated id. KV, GDN state, conv ring and the
  // logits row are bitwise one card's (P1). Every wait is bounded (prefill_timeout_ms); a
  // failure throws and marks the engine (reset() recovers), as a failed step does.
  // Defined in b70_prefill_host (runtime/prefill/pipeline_prefill.cc).
  void prefill(const std::vector<uint32_t>& ids, uint32_t chunk = 0);
  // The chunk b70-serve asks for a prompt of `prompt` ids: 2048 rows, and 4096 (when the cap is 4096) from 32k on. A
  // shorter prompt in 4096-row chunks has too few chunks for the two cards to overlap - b70-decode l0-int8 4k 3,780 ->
  // 3,152 t/s (one chunk) - while from 32k the wider chunk wins (32k 4,186 -> 4,379).
  uint32_t chunk_rows(size_t prompt) const {
    return std::min<uint32_t>(prefill_chunk_cap(), prompt >= 32768 ? 4096 : 2048);
  }
  // Everything prefill() sets up before its first chunk (each device's scratch, context,
  // and on l0-int8 its own linears' column scales). Idempotent. Refuses, by name, what has
  // no two-card walk: the composed reference attention, B70_PREFILL_PROFILE=1.
  void prepare_prefill();
  void set_prefill_backend(PrefillBackend b) { pf_backend_ = b; pf_backend_set_ = true; }
  PrefillBackend prefill_backend() const;   // defined in pipeline_prefill.cc
  // Engine::set_prefill_chunk_cap / prefill_chunk_cap, for both devices' per-chunk
  // buffers (and the hand-off's landing slots). Defined in pipeline_prefill.cc.
  void set_prefill_chunk_cap(uint32_t cap);
  uint32_t prefill_chunk_cap() const;
  // hook, as Engine's: after every mid-prompt chunk that ends on a block end
  // (chunks then end at block ends) and after the prompt's end. Mid-prompt, the hook runs
  // once BOTH devices have finished the block - the next chunk may already be running - and
  // save_state() inside it reads the block end's shadows (each device copies its GDN state
  // and conv ring there after a hooked chunk); save_kv() reads [0, end), which later chunks
  // do not write - except, MTP on, the head's row end - 1 (the next chunk's step_mtp_kv
  // starts there), which save_kv reads from its shadow. pos() reads the block end. A hook that throws leaves the state at its end
  // (the lists drain, the shadows go back), as on one card.
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }
  static constexpr uint32_t kBlock = 2048;   // Engine::kBlock
  // The last prefill(): wall time and each device's busy time (its chunks' walks, from
  // device timestamps around them), so a run shows which card the pipeline waited for
  struct PrefillStats {
    uint32_t chunks = 0;
    double wall_ms = 0;
    std::array<double, kPpDevices> busy_ms{}, busy_max_ms{};
    std::array<size_t, kPpDevices> launches{};
    // What the walk should have appended (step_stage_launches per chunk, the head) - the test machine
    // test holds `launches` to it.
    std::array<size_t, kPpDevices> expected_launches{};
  };
  const PrefillStats& last_prefill() const { return pf_stats_; }
  // The test hook above, between prefills.
  void set_prefill_hold_ms(uint32_t ms) { opt_.prefill_hold_ms = ms; }
  void set_prefill_timeout_ms(uint32_t ms) { opt_.prefill_timeout_ms = ms; }
  // Launches each device's prefill list has appended (0 before prepare_prefill(); the
  // l0-int8 column-scale passes count, as Engine::prefill_launches does).
  size_t prefill_launches(uint32_t dev) const;   // defined in pipeline_prefill.cc
  // The last prefill's logits row (device 1's prefill scratch, fp32 [kVocab]) - P1's
  // comparison with one card's prefill_scratch()->logits.
  std::vector<float> read_prefill_logits() const;   // defined in pipeline_prefill.cc

 private:
  struct Stage;
  struct PrefillDriver;   // pp_prefill_run's driver (pipeline_prefill.cc)
  void step_once();
  // one replay of a list on each device (step_once's protocol and bounds), and of
  // one list on device 1 alone (a draft). step_once is run_pair over the decode lists.
  void run_pair(l0::CmdList& list0, l0::CmdList& list1, const char* what);
  void run_one(uint32_t dev, l0::CmdList& list, const char* what);
  void require_mtp(const char* what) const;
  void require_spec(const char* what) const;   // the head or a drafter
  bool spec_on() const { return mtp() || drafter_ != nullptr; }
  uint32_t gdn_slots() const;   // MtpBuffers::kSlots (MTP), TapVerifyDims::kSlots (a drafter), 1
  // n staged tap rows of `staging` (device 1, [row][tap][hidden]) at positions pos .. pos + n - 1 into the
  // drafter's ring, 8 rows a replay of its projection list on device 1. Defined here; the prefill calls it.
  void drafter_project(const void* staging, uint32_t pos, uint32_t n);
  void mtp_step1();             // Engine::mtp_step1: one plain token with MTP on
  void mtp_normalise_live();    // Engine::mtp_normalise_live, on both devices
  // Defined in pipeline_engine.cc, called by prefill(): the live slot into slot 0, no
  // verify pending.
  void mtp_before_prefill();
  size_t slot_bytes() const;    // one whole-model verify slot (SPEC_SLOT_STRIDE x 4)
  const l0::Mem& live_gdn(uint32_t dev) const;   // a device's GDN state as save_state reads it
  // Waits (bounded) for device `dev`'s outstanding step, if any; true when none is left.
  bool settle(uint32_t dev);
  [[noreturn]] void fail(const std::string& what);
  Stage& st(uint32_t dev) const;

  uint32_t max_len_;
  PipelineOptions opt_;
  KvCache kv_;
  std::array<std::unique_ptr<Stage>, kPpDevices> stages_;
  std::unique_ptr<PipelineLink> link_;
  // null until prepare_prefill(). Declared after stages_ and link_, so it goes
  // first (its lists settle before the buffers they use are freed).
  std::unique_ptr<PipelinePrefillBase> pf_;
  PrefillBackend pf_backend_ = PrefillBackend::L0;
  bool pf_backend_set_ = false;
  std::optional<uint32_t> pf_chunk_cap_;   // unset = default_prefill_chunk_cap()
  BlockHook block_hook_;
  PrefillStats pf_stats_;
  // Set only while a mid-prompt block hook runs: save_state reads these (each device's
  // GDN state / conv ring shadow at the block end) instead of the live state.
  std::array<const l0::Mem*, kPpDevices> snap_gdn_{}, snap_conv_{};
  // and device 1's shadow of the head's hidden row (MTP on).
  const l0::Mem* snap_hh_ = nullptr;
  // And device 1's shadow of the head's KV row at the block end - 1 ([K row][V row][K scale]
  // [V scale]): the next chunk's step_mtp_kv writes that row (it reads x_end), and that chunk
  // may run while the hook does; save_kv over a range ending at snap_end_ reads the row here,
  // as it stood before the next chunk - what one card's hook, which runs between chunks, reads.
  const l0::Mem* snap_head_kv_ = nullptr;
  uint32_t snap_end_ = 0;
  // The head's KV at one position as the shadow holds it: {device bytes, offset in the
  // shadow, size} for the K row, the V row, then (int8) the K and V scales - size 0 when absent.
  struct HeadRowPart {
    uint8_t* dev;
    size_t shadow_off, bytes;
  };
  static std::array<HeadRowPart, 4> head_row_parts(const MtpBuffers& m, uint32_t pos);
  static size_t head_row_bytes(const MtpBuffers& m);   // the shadow's size: 2 x (row + scales)
  std::vector<uint32_t> draft_ids_;
  TapDrafter* drafter_ = nullptr;   // on device 1, borrowed
  static constexpr uint32_t kNoVerify = 0xFFFFFFFFu;
  uint32_t verify_k_ = kNoVerify, verify_pos_ = 0;
  [[=gs::Outside("pinned host memory: outside the device plan")]]
  std::unique_ptr<l0::Mem> host_rows_;   // host_rows(): pinned, device 1's context
  bool broken_ = false, drop_next_ = false;
  std::array<bool, kPpDevices> pending_{};   // a submitted step whose fence is not yet seen
  double last_tok_per_s_ = 0.0, last_gen_ms_ = 0.0, last_fence_ms_ = 0.0;
};

}  // namespace runtime
