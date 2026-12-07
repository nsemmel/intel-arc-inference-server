#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "loader/qwen4exp_loader.h"
#include "runtime/buffer_sizes.h"   // KvCache (device-free)
#include "runtime/capture.h"
#include "runtime/control.h"
#include "runtime/kv_pool.h"
#include "runtime/memory_plan.h"
#include "runtime/pipeline_engine.h"   // PipelineOptions, PipelineLink (unchanged)
#include "runtime/qwen4exp/qwen4exp_buffers.h"
#include "runtime/qwen4exp/qwen4exp_capture.h"   // ListSpec, MtpBinding
#include "runtime/qwen4exp/qwen4exp_ple_stage.h"
#include "runtime/tap_drafter.h"

namespace runtime::prefill {
class Context;   // runtime/prefill/context.h (the prefill library)
}

// Qwen3.8-Flash-Next's decode loop - runtime::Engine's contract (KolibriEngine's arrangement) on one
// card or, pieces, two: it owns the weights (each layer on its device: loader::load_qwen4exp's parts,
// the PLE table in host USM), one Qwen4ExpBuffers and one captured list per device, and a token is a replay of
// the lists. A prompt is fed one id per replay (`ingest`); the prefill, the snapshots and MTP are added on top.
//
// **At construction:** the PLE hash constants (multipliers, head sizes, offsets - the descriptor's, which the
// loader held equal to the checkpoint's I64 tensors) are written to the PLE device, and the PLE table's host
// ranges are read back BY THE DEVICE (q4_ple_check: the first u64 of every 2 MiB page through the pointer table)
// against the page words the loader recorded - a mismatch throws naming the range and the page (an aliased or
// unmapped host page: the xe hazard). With the expert tier's table, each device
// reads sampled words of every routed block through its table (q4_expert_check: every 2 MiB page of every VRAM arena
// and host mirror) against the checkpoint's - a mismatch throws naming the device, layer, expert and block.
//
// **Two cards** (rules, KolibriEngine's): layers [0, s) on device 0 with the embedding, [s, L) plus
// the head on device 1. The host submits list 0 then list 1 and waits on device 1's fence (bounded); the lists
// order themselves through the hand-off - the MATERIALISED 4-stream H crosses (20 KB). The token's way back:
// device 1's argmax writes the id and advances pos; after the fence the host copies device 1's Control into
// device 0's. set_token writes both. A lost hand-off host-signals the event (so the queue drains), throws naming
// it, and marks the engine until reset().
//
// **The DFlash drafter** (`--spec dflash`, in place of the MTP head; one card or pp, one request): the drafter
// (runtime/tap_drafter.h, borrowed) lives on the last device beside the output head, its draft list bound to that
// device's Control and the target's embedding (host RAM) and head. The verify lists at M = 1..4
// (no head's KV pass) tap layers tap_layers()'s outputs into its taps() rows (device 0's straight into the last
// device's memory, before its hand-off); commit(j, t) replays its projection of rows 0..j on the last device;
// draft_tap(k, T, seed) replays its draft list there and copies the drafts into every device's cur_token[1..k]. With
// it ingest() and generate() run verify(0) + commit(0) per id (pos 0 included), prefill() taps the call's last
// window() positions into a staging on the last device and projects each chunk's rows once every device has finished
// it (before the chunk's hook), and the snapshots carry the ring after the state.
//
// **The injected run** (debug input): set_injected_selection(true) switches every replay to a
// second capture per device whose QSA layers read their lists from host-USM rows the caller writes before each
// replay (injected_list), without q4_qsa_score / _select; its launch count is injected_launches().
namespace runtime::qwen4exp {

// prefill() and its accessors are DEFINED in b70_qwen4exp_prefill (runtime/qwen4exp/
// qwen4exp_prefill_engine.cc), not in b70_qwen4exp_runtime - KolibriEngine's arrangement (runtime/kolibri/
// kolibri_engine.h): a target that never prefills links what it always linked; one that does links
// b70_qwen4exp_prefill. The prefill state is lazy (allocated by the first prefill or prepare_prefill), so a
// decode-only engine holds exactly what it did.
struct Qwen4ExpPrefillState;   // runtime/qwen4exp/qwen4exp_prefill_engine.cc

class Qwen4ExpEngine {
 public:
  // `devices[i]` is the context of placement device i (device 1 a view of device 0's context); `model` was
  // loaded onto them at `max_len`. debug_tap: the per-layer H copy the partial-forward gate reads. Two devices:
  // throws when device 0 cannot access device 1's memory (zeDeviceCanAccessPeer).
  // `cap`: the verify lists' capture override - tests and probes only (CaptureOptions::force_linear Gemv
  // binds the earlier gemv / gemv_i8w at M >= 2; the default binds gemm_sm there, runtime::gemv_kind).
  // cpu_experts (b70-decode / b70-serve --host-experts auto|gpu|cpu): Adaptive (auto) computes the host-memory
  // experts on the CPU where the startup measurement says it is faster; All (cpu) on the CPU always; Off (gpu) reads them
  // over PCIe.
  // model.desc.seqs (b70-serve --max-num-seqs, up to kMaxSeqs): that many requests' state - each its own buffers (the
  // persistent group and the decode scratch at max_len), hand-off and head buffers, and captured lists on every device;
  // select() picks the one every call below acts on. 1: one request, today's engine. Above 1 their KV is one page pool
  // a device (the KV page pool below): each request reads and writes its positions through its page table.
  //
  // **The KV page pool** (several requests): every device holds one Qwen4ExpPool - its QSA layers' K / V, scales and
  // indexer keys, the MTP head's on the last device - of pool_pages(desc, max_len) pages of kKvPage positions; ONE host
  // runtime::KvPool hands them out, so a request's page table is the same on every device (each device's pool holds its
  // own layers' rows of a page). A request takes the pages a call writes before it runs - a step (plain, verify, the 16-
  // and 8-row lists: up to pos + its rows), a draft chain (up to pos + k: the head's rows), a prefill (the call's
  // positions), load_kv (up to end) - its new table entries written to every device first, and throws with nothing
  // written when the pool cannot cover them (never at the default pool: every request's pages at the cap). reset()
  // gives the request's pages back, each zeroed below the positions it wrote (as a fresh request's KV is zero). Each
  // list of the request binds the paged binaries over its table (runtime/qwen4exp/qwen4exp_capture.h), so a request
  // alone computes what the one-request engine computes, bit for bit; snapshots keep their host layouts.
  // `drafter` (null: none): the DFlash drafter on the last device (its buffers at max_len), borrowed - it must outlive
  // the engine; the model is loaded without the MTP head. Attach its draft list afterwards (control_block(devices() -
  // 1), the embedding of device 0 and the last device's head). Several requests: a drafter session each (its ring,
  // taps, control block and lists; TapDrafter::add_turn_sessions), so attach each request's draft list too - request
  // r selected, its control_block(devices() - 1) (dflash::DFlashDrafter::attach_sessions).
  Qwen4ExpEngine(std::vector<l0::Context*> devices, loader::Q4LoadedModel model, uint32_t max_len,
                 bool debug_tap = false, const PipelineOptions& opt = {}, const CaptureOptions& cap = {},
                 CpuExperts::Mode cpu_experts = CpuExperts::Mode::Off, TapDrafter* drafter = nullptr,
                 const CpuExperts* cpu_pool_of = nullptr);
  ~Qwen4ExpEngine();
  Qwen4ExpEngine(const Qwen4ExpEngine&) = delete;
  Qwen4ExpEngine& operator=(const Qwen4ExpEngine&) = delete;

  // The request every other call acts on (0 after construction); each request's verify pending its commit, its
  // position and its pending id stay its own.
  void select(uint32_t seq);
  uint32_t selected() const { return seq_; }
  // Two requests in flight: the calling thread's calls act on request `seq` from now on, whatever is selected. Each
  // request's calls then run on its own thread, two requests' steps at once (their lists on their own queues: each
  // card runs whichever request's half is ready); a prefill waits for every step in flight and holds the others back
  // until it ends (its scratch is shared, and between prefills lent to the expert tier).
  void bind(uint32_t seq);
  uint32_t seqs() const { return uint32_t(seqs_.size()); }
  // The KV page pool (0 pages: one request, no pool): its pages, those free, those request `seq` holds (its positions'
  // order, the host table), and (tests) request `seq`'s table as device `dev` holds it, its first pages_held entries.
  uint32_t kv_pool_pages() const { return pool_ ? pool_->pages_total() : 0; }
  uint32_t pages_free() const;
  uint32_t pages_held(uint32_t seq) const;
  // The bound / selected request's pages up to position `upto` (b70-serve's scheduler takes them before a prompt
  // chunk or a step writes there): false - nothing taken - when the free pages do not cover them.
  bool take_pages(uint32_t upto);
  std::vector<uint32_t> pool_pages_of(uint32_t seq) const;
  std::vector<uint32_t> read_page_table(uint32_t dev, uint32_t seq);

  // Zeroes every device's persistent group (control, KV, indexer keys and tails, GDN state and rings, the PLE
  // rings) and the hand-off buffers; clears a failed hand-off.
  void reset();
  // reset() and the expert tier back to the load's: the prefill scratch's lent experts as the load left them
  // (POST /v1/control/reset, b70-decode's --prefill-length list)
  void reset_to_load();
  // The host-memory experts' CPU route (--host-experts auto or cpu, where some layer has a host mirror) of the
  // selected request (each request has its own: two in flight hand off at once); null without.
  CpuExperts* cpu_experts() { return q().cpu.get(); }
  // One replay per id; ids must be < vocab. pos advances by ids.size().
  void ingest(const std::vector<uint32_t>& ids);
  // Greedy-generates n ids (Engine::generate's contract: id i is the previous fence's, the (n+1)-th is left
  // pending in cur_token).
  std::vector<uint32_t> generate(uint32_t n, const std::function<void(uint32_t)>& on_token = {});
  void set_token(uint32_t id);
  uint32_t pending() const;
  uint32_t vocab() const { return model_.desc.vocab; }

  // --- the injected run (debug) -----------------------------------------------------------------
  // On: every following replay runs the injected capture (built on first use); off: the normal one.
  void set_injected_selection(bool on);
  bool injected() const { return injected_; }
  // QSA layer qsa_index's host-USM row (kM = 1): positions [0, count), the count at word kCountWord. The caller
  // writes it before each replay.
  uint32_t* injected_list(uint32_t qsa_index);
  size_t injected_launches() const;

  double last_tok_per_s() const { return last_tok_per_s_; }
  double last_gen_ms() const { return last_gen_ms_; }
  double last_fence_ms() const { return last_fence_ms_; }

  // bf16 [layers][10240] of the last replay, each layer's row from the device holding it (debug_tap).
  std::vector<uint16_t> read_debug_H();
  // fp32 [layers][router_n] of the last replay: each MoE layer's router GEMV output before q4_route's bf16 rounding
  // (debug_tap; a MoE model).
  std::vector<float> read_debug_router();
  // u32 [layers][32]: every layer's route row of the last replay (kernels::qwen4exp::route).
  std::vector<uint32_t> read_routes();
  // of the last plain step's routed experts, those read from host memory (step_misses over
  // every device's part) - a sample off the timed path.
  uint32_t read_step_misses();
  // Of the last verify's rows: the distinct routed experts summed over the layers, and those read from host memory.
  std::pair<uint32_t, uint32_t> read_verify_misses();
  // QSA layer `layer`'s selection of the last replay: positions [0, count) then the count (count + 1 words).
  std::vector<uint32_t> read_selection(uint32_t layer);
  // fp32 [qsa layers][2]: the 512th / 513th block scores of the last replay (+INF / -INF without a cut).
  std::vector<float> read_selection_diag();
  // fp32 [max_len / 4]: row 0's block scores of the last replay in the LAST QSA layer (a device's QSA layers share the
  // scores row, so only the last one's survive) - the prefill test's selection judge.
  std::vector<float> read_last_qsa_scores();
  // u64 [16]: the PLE row ids of the last replay (the golden set's ple.ids row).
  std::vector<uint64_t> read_ple_ids();
  // fp32 [vocab]: the last replay's logits (the last device's).
  std::vector<float> read_logits();
  void read_logits_into(float* host);
  // bf16 [count][2][256] of QSA layer `layer`'s K (or V) for positions [first, first + count) (--kv-cache int8: the
  // int8 codes, two a word).
  std::vector<uint16_t> read_kv(uint32_t layer, uint32_t first, uint32_t count, bool v);
  // bf16 [count][128] of QSA layer `layer`'s compressed indexer keys for blocks [first_block, + count).
  std::vector<uint16_t> read_idx_keys(uint32_t layer, uint32_t first_block, uint32_t count);
  // Every persistent byte of layer `layer` (QSA: K, V, the indexer keys and the tail ring; GDN: the state and
  // the conv ring) and, on the PLE layer, the PLE rings after them - the same bytes on one card and two (the
  // comparisons).
  std::vector<uint8_t> read_layer_state(uint32_t layer);
  Control control(uint32_t dev) const;

  MemoryComponents memory_use(uint32_t dev) const;
  std::string memory_line() const;   // one line per device

  uint32_t pos() const;
  uint32_t max_len() const { return max_len_; }
  size_t launches() const;           // every device's list
  size_t launches(uint32_t dev) const;
  uint32_t devices() const { return uint32_t(q().st.size()); }
  uint32_t split() const { return model_.placement.split; }
  const loader::Q4LoadedModel& model() const { return model_; }
  const CapturedStep& step(uint32_t dev) const;
  // Probes only, one card: the decode list rebuilt with a timestamp event a launch, replayed `replays` times (each
  // replay decodes one id, pos advances); returns each launch's mean device time in us, walk order (step(0).labels).
  std::vector<double> profile_decode(uint32_t replays);
  // P4's test hook (PipelineEngine's): the next step submits device 1's list only - a hand-off that never
  // arrives. The step must throw within the bounds, never hang.
  void drop_next_handoff() { drop_next_ = true; }
  // The PLE table's device read-back at construction: pages checked (q4_ple_check).
  size_t ple_pages_checked() const { return ple_pages_checked_; }
  // --n-gram-location ssd (the model loaded with its PLE reader): every step's PLE q rows are read from the drive right before
  // its submit (the request's Q4PleStage; the rows whose ids exist earlier - the next token at commit, each draft as it
  // is made - are read ahead), and each prompt chunk's before its walk. On: after every step the card's ids_out rows
  // are read back and compared with the ids the host read (b70-decode's check; one small copy a step) - steps
  // compared and those that differed.
  void check_ple_ids(bool on) { ple_check_ = on; }
  std::pair<uint64_t, uint64_t> ple_id_checks() const { return {ple_checked_, ple_mismatched_}; }
  // The expert tier's device read-back at construction (the table form): block words read through each device's
  // table and held to the checkpoint's (q4_expert_check over loader::Q4DevicePart::check_*); 0 in the direct form.
  size_t expert_words_checked() const { return expert_words_checked_; }

  // --- prefill (defined in b70_qwen4exp_prefill) --------------------------------------------------------
  // Runs `ids` from the current pos in chunks of `chunk` (0 = prefill_chunk(ids.size())) through qwen4exp_prefill.h's
  // walk on every device, then decode's head on the last row: leaves pos += ids.size() on every device and the first
  // generated id pending in cur_token (Engine::prefill's contract). The state it writes (KV, compressed keys and tail
  // rings, GDN state and conv rings, the PLE rings) is decode's to a cosine bar (the GEMMs' sum orders, the chunked GDN,
  // the flash walks), not bitwise. A prompt may be continued by another prefill. Two
  // devices: each chunk runs layers [0, s) on device 0, crosses by hand-off at chunk size (a second
  // PipelineLink a slot), then layers [s, L) on device 1, device 0 running chunk j + 1 while device 1 runs chunk j
  // (qwen4exp_prefill_engine.cc: the overlap; bitwise the sequential order's). A lost hand-off host-signals the event, throws naming it and marks
  // the engine until reset(). With injected() on, the sparse rows read the lists set_prefill_injector's callback writes before
  // each chunk (q4_qsa_score / _select not launched).
  void prefill(const std::vector<uint32_t>& ids, uint32_t chunk = 0);
  // Several requests' prompt pieces in ONE pass (qwen4exp_prefill.h prefill_pass; one device) or, on two devices (pp),
  // two passes walked as prefill() walks a pair of chunks (prefill_pair_pp: the runs fill the first pass in order, the
  // run that does not fit leads the second with its rest): run i is request runs[i].slot's next
  // runs[i].n ids from its pos; `last`: they end its prompt. Per run the set-up prefill() does (its buffers claimed,
  // its pages taken, its GDN rows flushed, its pending verify dropped, its n-gram rows staged), the pass over every
  // run's rows (each run's MTP head pass, and the DFlash drafter's taps of its rows inside the window of its end,
  // projected into its session's ring after the call), then each run's state as prefill() of its ids leaves it (a run
  // that does not end its prompt: its pos + n). A run that ends its prompt has its first id from prefill_head(slot),
  // each before the next prefill_runs. Each slot at most once, together at most the scratch's rows a pass; no block
  // hook (the caller cuts each run at its snapshot points and stores after the call), no injected selection. One run
  // followed by its prefill_head is prefill() of the same ids at one chunk, bitwise (two devices: it IS prefill(), its
  // head run there); a run in a pass is bitwise its prefill() where its rows and the pass's are on the same side of
  // prefill::kPfSmallMaxRows.
  struct PrefillRunIn {
    uint32_t slot = 0;
    const uint32_t* ids = nullptr;
    uint32_t n = 0;
    bool last = false;
  };
  void prefill_runs(std::span<const PrefillRunIn> runs);
  // The head of slot `slot`'s ending run of the last prefill_runs call: decode's final mixer, lm_head and the argmax
  // from its last row (pos = the prompt's end, the first id in cur_token, as after prefill()).
  void prefill_head(uint32_t slot);
  // The chunk rows a prompt of n ids takes: kPfC up to kPfC ids (one chunk either way; its walk leaves a wider scratch's
  // tails lent) and, on two devices, from 2 x kPfCWide to 4 x kPfCWide ids - two to four pairs the devices overlap where
  // kPfCWide rows make one or two (measured: pp 8k 3,748 -> 4,234 t/s, 12k 4,412 -> 4,695, 16k 4,845 -> 4,955; at 4k
  // and 6k one kPfCWide chunk or pair stays faster, 3,719 / 3,554 against 3,217 / 3,474); else pf_long_chunk - at most
  // kPfCWide under kPfLongFrom ids, whose walk leaves a wider scratch's far tails lent.
  uint32_t prefill_chunk(size_t n) const {
    if (n <= kPfC || (devices() == 2 && n >= 2 * size_t(kPfCWide) && n <= 4 * size_t(kPfCWide))) return kPfC;
    return pf_long_chunk(n, model_.pf_rows);
  }
  // Allocates every device's prefill scratch, Context and (two devices) the prefill link, and checks every binary the
  // walk binds exists; prefill() calls it. A CLI calls it before timing the first prefill.
  void prepare_prefill();
  // Every layer's host-memory experts read once on each device's read-ahead copy list, all devices at once, waited
  // for, then the lend refilled (the read went through the buffers it lends); the ms it took. Without it the first
  // prefill after a load pays the first reads of the mirrors: b70-serve calls it last at load, as under tp.
  double read_host_experts();
  // Launches every device's prefill Context has appended since it was made (0 before the first prefill).
  size_t prefill_launches() const;
  size_t prefill_launches(uint32_t dev) const;
  bool prefill_ready() const { return pf_bytes_ != 0; }
  // u32 [layers][walk rows][32]: every layer's route rows of the last chunk (rows [0, C) written; pf_route_at at the last
  // prefill's walk rows: at most kPfCWide, or pf_rows under a wider chunk), each
  // layer's from the device holding it. Throws before the first prefill.
  std::vector<uint32_t> read_prefill_routes();
  // QSA layer `layer`'s selection rows of the last chunk, u32 [walk rows][kListRow] (positions [0, count), the count at
  // kCountWord; rows [0, C) written, the dense rows' identity lists only when the chunk had sparse rows - or the
  // injected rows when injected() is on).
  std::vector<uint32_t> read_prefill_selection(uint32_t layer);
  // fp32 [walk rows][max_len / 4]: the last chunk's rows' block scores in the LAST QSA layer (read_last_qsa_scores' rule;
  // rows [0, C) written when the chunk had sparse rows).
  std::vector<float> read_prefill_last_qsa_scores();
  // The injected run on prefill (debug input): with injected() on, before each chunk the engine calls
  // `f(qsa_index, pos, rows, lists)` for every QSA layer, `lists` the host-USM rows [rows][kListRow] the chunk's sparse
  // rows read (positions [0, count), count at kCountWord).
  using PrefillInjector = std::function<void(uint32_t qsa_index, uint32_t pos, uint32_t rows, uint32_t* lists)>;
  void set_prefill_injector(PrefillInjector f) { pf_inject_ = std::move(f); }
  // block (runtime::Engine::kBlock); prefix cache hooks into the chunk walk: with a hook set every
  // chunk ends at a multiple of its stride, at the prompt's last block end below its end, or at the prompt end, and
  // the hook runs at each snapshot point (pos == end_pos, n_active 0 on every device) while the devices run the next
  // chunk (two cards: the next pair) - save_state reads the state the walk copied there, save_kv the rows below it -
  // and once at the prompt end (the first generated id in cur_token, every device idle). One card hooks each chunk's
  // end before the prompt's; two cards walk pairs and hook a pair's end, and inside a pair the prompt's last block end
  // or the last chunk start kPrefillTail positions back, as under tp.
  static constexpr uint32_t kBlock = 2048;
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }

  // --- prefix-cache snapshots ---------------------------------------------------------------
  // The state at pos (the GDN states and conv rows, the PLE history, the QSA layers' open-block raw keys; with the MTP
  // head its tail and R_{pos-1}) and the blocks (K / V rows and the complete blocks' compressed keys; the head's last):
  // runtime/qwen4exp/qwen4exp_sizes.h's state_runs / kv_runs give both HOST layouts, the same under --parallel 1 and --parallel pp
  // (rule). state_bytes() is 115,651,592 B at the real 48 layers and kv_bytes(n) the blocks of n positions
  // from a block start (24,792 B a position; derived). save_state copies the state at pos() (the zero runs' history:
  // zeros, the PLE ids as EOS; the rows a commit left replayed first); load_state writes it back and sets pos on every
  // device (n_active 0; the GDN state into gdn_state with no committed rows over it; the prefill that follows every
  // restore, sets the pending id). save_kv / load_kv copy [begin, end), begin a multiple of 4 (the
  // cache's is of kBlock); begin == end copies nothing. Every
  // call runs on the devices' immediate lists with no step of the request in flight and waits for another request's
  // prefill (a failed hand-off is reset by load_state,
  // which overwrites everything a session reads). kv_cache() is the descriptor's KV form (Int8 with
  // --kv-cache int8, its scales runs of their own), the prefix cache's kv_form 0 / 1.
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t n_pos) const;
  KvCache kv_cache() const { return model_.desc.kv8 ? KvCache::Int8 : KvCache::Bf16; }
  void save_state(void* host);
  void load_state(const void* host, uint32_t pos)
    pre(pos <= max_len_);
  void save_kv(uint32_t begin, uint32_t end, void* host);
  void load_kv(uint32_t begin, uint32_t end, const void* host);

  // --- the DFlash drafter (see the header) -------------------------------------------------
  TapDrafter* tap_drafter() const { return drafter_; }
  // The deepest k a drafter's round verifies (its max_k within the 4-row lists, or the 8-row ones where they are
  // built); 0 without a drafter.
  uint32_t max_draft() const {
    return drafter_ ? std::min(eight_ ? kDfRows - 1 : kMaxDraftRows - 1, drafter_->max_k()) : 0;
  }
  // The drafter's block of k drafts at pos (1 <= k <= max_verify_k()) into every device's cur_token[1..k]; the readback.
  const dflash::DFlashDraftOut& draft_tap(uint32_t k, float temperature, uint64_t seed);
  // Several requests' blocks in the drafter's batched draft (one card or pp, after build_rows and the drafter's
  // attach_rows, on the drafter's device):
  // each run request `slot`'s block of k + 1 rows (1 <= k <= its max_verify_k(); greedy at temperature 0, else the
  // walk keyed by `seed`), the runs packed into the drafter's rows a pass (TapDrafter::draft_rows_max; more passes
  // when they do not fit). Each request's drafts land in its cur_token[1..k] (what verify_rows reads) and its
  // session's readback (tap_readback). Every run's deferred projection runs first.
  struct DraftRun {
    uint32_t slot = 0, k = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
  };
  void draft_tap_rows(const std::vector<DraftRun>& runs);
  const dflash::DFlashDraftOut& tap_readback(uint32_t slot) const { return drafter_->readback(slot); }
  bool tap_samples() const { return drafter_ && drafter_->samples(); }
  uint64_t drafter_key() const { return drafter_ ? drafter_->key() : 0; }
  // Device dev's Control block (the drafter's draft list binds the last device's).
  const l0::Mem& control_block(uint32_t dev) const;

  // --- the MTP head - draft / verify / commit (runtime/engine.h's contracts) -----------------
  //
  // On iff the model was loaded with its head (loader::load_qwen4exp(..., mtp = true)); off, none of this allocates
  // or captures anything and every call below throws. On, every device's scratch holds kVerifyRows rows and its GDN
  // layers their pending rows, the last device the head's buffers (runtime/qwen4exp/qwen4exp_sizes.h), and
  // the engine captures a verify list per M = 1..4 and a GDN flush list on every device and kMaxDraft draft lists on
  // the last.
  //
  // One iteration at pos = n, pending id x_n in cur_token[0] (every device's):
  //   draft(k)       the head drafts d_1..d_k on the last device: step i at position n - 1 + i on (R, t) - step 0 on
  //                  (R_{n-1}, x_n), step i on (its own pre-mixer H, d_i); step 0 selects its QSA blocks, later steps
  //                  attend step 0's list. The ids go to
  //                  every device's cur_token[1..k] and draft_ids(); draft i's logits (q_i) are the head's row i
  //                  (read_draft_logits_into). `pick(i)` (the sampled path) replaces the on-card argmax as d_{i+1}.
  //                  `more(i, p)` (greedy): p the head's softmax probability at draft i's argmax (fp32,
  //                  max-subtracted, draft_prob.cl); false stops drafting there, so draft_ids() may hold fewer than k.
  //   verify(k)      the main model at M = k + 1 rows (x_n, d_1..d_k at n..n+k) on every device: row r's argmax in
  //                  verify_ids()[r], its logits row r (read_logits_into(host, k + 1)), its GDN recurrence inputs into
  //                  the pending rows (no per-row state), every row its own selection and top-10; then the
  //                  head's KV pass over the rows (positions n - 1 .. n + k - 1 from (R_{n-1+r}, x_{n+r})).
  //   commit(j, t)   j accepted drafts (0 <= j <= k): pos = n + j + 1 on every device, rows 0..j left for the next
  //                  launch to replay into the GDN state (Control::gdn_pend), R_{n+j} the next draft's R, t the pending
  //                  id. Rows past j are stale and never read.
  // verify(0) + commit(0, verify_ids()[0]) is one plain token; with the head on, ingest() and generate() run exactly
  // that (pos 0: the plain list, then its pre-mixer H into the head's R row), so the head's KV stays filled whatever
  // mix of plain and speculative steps runs; prefill() runs the head's pass per chunk.
  // verify(k) needs 1 <= pos and pos + k + 1 <= max_len; max_verify_k() is the largest k allowed now.
  static constexpr uint32_t kMaxDraft = runtime::qwen4exp::kMaxDraft;   // 3: verify at M <= 4
  static constexpr uint32_t kMaxDraftRows = runtime::qwen4exp::kVerifyRows;
  bool mtp() const { return q().mtp != nullptr; }
  uint32_t max_verify_k() const;
  void draft(uint32_t k, const std::function<uint32_t(uint32_t i)>& pick = {},
             const std::function<bool(uint32_t i, float p)>& more = {});
  bool draft_probs() const { return mtp(); }   // every draft step ends with its probability (cli::pp's step-K choice)
  const std::vector<uint32_t>& draft_ids() const { return q().draft_ids; }
  void verify(uint32_t k);
  // Several requests' verifies in one list (build_rows' lists: one card, or pp a list a device; 2..4 requests,
  // distinct): run i is request `slot`
  // with its pending id and k <= kMaxDraft drafts in its Control (as verify(k) reads them). The embedding, the linears,
  // the router, the MoE (each distinct expert read once over every row) and the head's logits run once over all rows;
  // each request's PLE block, GDN step, attention and head's KV pass on its own kVerifyRows rows (the rows past its k
  // verify copies of its last draft, which commit never keeps). Afterwards each request is as after its own verify(k):
  // bound or selected, verify_ids(), read_logits_into() and commit() act on its rows. rows_ids() holds every run's
  // k + 1 argmaxes back to back, read_rows_logits_into their logits rows. A run without room for kVerifyRows rows
  // (pos + 4 > max_len), or a lone run, takes its own verify(k).
  struct Run {
    uint32_t slot, k;
  };
  void verify_rows(const std::vector<Run>& runs);
  // The shared 16 rows' buffers and a list for each set of 2..4 requests (one card with MTP or the DFlash drafter, pp
  // with the drafter - a list a device, the rows' hand-off at 16 rows; without the CPU experts route, the rows' MoE
  // built), and with MTP each set's draft_rows lists; a no-op otherwise. b70-serve
  // builds them for several requests on one card, and on pp beside Qwen4-35B-A3B's drafter from 3 requests. Beside the drafter the list taps the drafter's layers of every row
  // into its rows_taps() (row r at row r; no head's KV pass), and a request's commit after it copies its committed rows
  // into its session's taps before its projection; a run then verifies k <= rows_max_k(n): two requests each 8 rows
  // (their parts the 8-row lists' wide forms, the commit list writing their rings), more 4 rows each.
  void build_rows();
  bool rows_built() const { return rs_[0].st != nullptr; }
  // the drafts a run of a verify over `n` requests takes: kDfRows - 1 for two beside the drafter (each request's 8 rows,
  // the list's 16 split two ways), else kMaxDraft (4 rows each)
  uint32_t rows_max_k(uint32_t n) const { return n == 2 && !rs_[0].lists8.empty() ? kDfRows - 1 : kMaxDraft; }
  // Several requests' MTP drafts (each `k` steps; 2..kMaxDraftRows requests): draft step s of every request still
  // drafting in one list - each request's head step on its own buffers, the head GEMV once over their rows - then each
  // request's draft id from pick(the request's index in `runs`, s, its argmax) (the argmax for greedy). Each request's
  // draft_ids() as its own draft(k)'s. Without the rows' lists, or for a lone request, each its own draft(k).
  void draft_rows(const std::vector<Run>& runs, const std::function<uint32_t(size_t, uint32_t, uint32_t)>& pick);
  // request m of the last draft_rows' head row at its current step (pick's sampled path), fp32 [vocab]
  void read_draft_row_logits_into(float* host, uint32_t m);
  const uint32_t* rows_ids() const { return rows_ids_.data(); }
  void read_rows_logits_into(float* host, uint32_t r0, uint32_t n);
  // probes: each launch of the runs' list (its label) and its mean us over `replays` verify_rows + commit(0)
  std::vector<std::pair<std::string, double>> profile_rows(const std::vector<Run>& runs, uint32_t replays);
  // cli::SlotsEngineT's names for the requests (the engine's sequence slots)
  static constexpr uint32_t kMaxRows = kWideRows;
  uint32_t slots() const { return seqs(); }
  uint32_t slot_len(uint32_t) const { return max_len_; }
  uint32_t max_rows() const { return (group1_ ? 2 : 1) * kWideRows; }   // two row groups past 4 requests
  bool share_page(uint32_t, uint32_t, uint32_t) { return false; }   // no prefix pages shared between requests
  l0::Context& context() const { return stage_ctx(0); }
  const uint32_t* verify_ids() const;   // the last device's out_token[0..k]
  // `defer_projection` (the drafter): its projection of the committed rows stays pending and runs at the front of the
  // next draft_tap's submit (every other call that reads or rewrites the taps or the ring runs it first).
  void commit(uint32_t j, uint32_t next_token, bool defer_projection = false)
    pre(next_token < model_.desc.vocab);
  // prompt lookup: draft i's id from outside (every device's cur_token[1 + i]) before verify(k); i up to
  // kWideK - 1 for the 16-row list (wide_cur[1 + i]), up to kDfRows - 2 for the 8-row lists.
  void set_draft_input(uint32_t i, uint32_t id);
  // The 8-row verify lists (M = 5..8; the drafter's, or the head's under CaptureOptions::eight_rows): verify(k) at
  // k = 4..7 runs list M = k + 1 - the 16-row list's form, its commit list writing the accepted rows' ring slots.
  static constexpr uint32_t kDfRows = runtime::qwen4exp::kDfRows;
  bool eight_built() const { return eight_; }
  // The 16-row verify list (one card and pp; prompt lookup's long runs): verify(kWideK) checks 15 drafts set by
  // set_draft_input, verify_ids() then holds its 16 argmaxes and commit(j, t) takes j up to 15 - the commit also
  // writes the accepted rows' ring slots (the list writes none, so a rejected row leaves nothing the next step
  // reads). max_wide_k(): kWideK where the list is built and its 16 rows fit at pos, else 0.
  static constexpr uint32_t kWideK = runtime::qwen4exp::kWideK;
  bool wide_built() const { return wide_; }
  uint32_t max_wide_k() const;
  size_t wide_list_launches() const;
  // Probes only: the 16-row list (or an 8-row one at M = 5..8, or the verify list at M <= 4) rebuilt with a timestamp
  // event a launch on every device, replayed `replays` times (copies of the pending id as drafts, then commit(0)); each
  // launch's label ("d<device> ...") and mean device us; a wide-form list with the CPU route where it is on, and a last
  // row "host wall ms" (its mean wall time in us).
  std::vector<std::pair<std::string, double>> profile_wide(uint32_t replays, uint32_t M = kWideRows);
  // The last verify's (or plain step's) logits rows [0, rows) - fp32 [rows][vocab] - and draft step i's head row.
  void read_logits_into(float* host, uint32_t rows);
  void read_draft_logits_into(float* host, uint32_t i);
  // Pinned host rows for the sampled path (EngineAdapter's): `floats` fp32, allocated once (grown on demand).
  float* host_rows(size_t floats);
  // u32 [layers][M][32]: the last verify's route rows (M = its k + 1), each layer's from the device holding it - the
  // per-layer union of experts over the verify rows is the MTP verify's expert term.
  std::vector<uint32_t> read_verify_routes();
  uint32_t last_verify_rows() const { return q().last_verify_m; }
  // QSA layer `layer`'s selection of the last verify's row r (positions, then the count) - M2's per-row compare.
  std::vector<uint32_t> read_verify_selection(uint32_t layer, uint32_t r);
  // fp32 [48][128][128] of GDN layer `layer`'s committed state (the rows the last commit left replayed first).
  std::vector<float> read_gdn_state(uint32_t layer);
  // u32 [count + 1] of draft step 0's selection (positions, then the count) and step i's route row (the head's MoE).
  std::vector<uint32_t> read_draft_selection();
  std::vector<uint32_t> read_draft_routes(uint32_t i);
  // bf16 [10240] of the head's R row 0 (R_{pos-1}) and of the last draft step's pre-mixer H (the next step's R).
  std::vector<uint16_t> read_mtp_R();
  std::vector<uint16_t> read_draft_H();
  // M1's test hook: replace R_{pos-1} (hh row 0) - the head then drafts on a reference's R (bf16 [10240]).
  void write_mtp_R(const std::vector<uint16_t>& R);
  size_t verify_list_launches(uint32_t M) const;   // every device's verify list at M
  size_t draft_list_launches(uint32_t i) const;
  // The head's KV / compressed keys of positions [first, first + count) (bf16 [count][2][256] - int8: the codes, two
  // a word - / blocks [count][128]); with several requests through the selected request's page table, as read_kv.
  std::vector<uint16_t> read_mtp_kv(uint32_t first, uint32_t count, bool v);
  std::vector<uint16_t> read_mtp_idx_keys(uint32_t first_block, uint32_t count);

 private:
  struct Stage;
  // a device's pieces for the prefill half (b70_qwen4exp_prefill), which cannot see Stage.
  l0::Context& stage_ctx(uint32_t dev) const;
  Qwen4ExpBuffers& stage_buffers(uint32_t dev) const;
  Control* stage_control(uint32_t dev) const;
  l0::CmdList& stage_imm(uint32_t dev) const;
  void step_once();
  bool settle(uint32_t dev);
  [[noreturn]] void fail(const std::string& what);
  Stage& st(uint32_t dev) const;
  void build_injected();
  void ple_init();
  void ple_consts();
  void expert_check();
  CapturedStep& active(uint32_t dev) const;
  // One step over every device's list `lists[dev]` (the hand-off, the bounds, the Control mirror) - step_once's
  // body; the plain step, the verify lists.
  // `wide`: a wide-form list (its rows' ids in Control::wide_cur; --n-gram-location ssd stages them from there).
  void submit(const std::vector<CapturedStep*>& lists, bool wide = false);
  // a snapshot run's device bytes (the GDN state's live slot with the MTP head).
  uint8_t* snap_ptr(const SnapRun& r) const;
  void settle_all(const char* what);
  // the MTP head's plain token (verify(0) + commit(0), or at pos 0 the plain list and R_0 into hh row 0),
  // what ingest() and generate() run with the head on; the rows the last commit left replayed into gdn_state
  // on every device (the flush lists, at n_active 0; before anything that reads gdn_state directly: a snapshot, a
  // prefill); the check every MTP call starts with.
  void mtp_step1();
  void flush_gdn();
  void verify_wide(uint32_t M, const std::vector<CapturedStep*>* lists = nullptr);
  void require_mtp(const char* what) const;
  void require_spec(const char* what) const;   // the head or the drafter
  bool spec_on() const { return q().mtp != nullptr || drafter_ != nullptr; }
  // n staged tap rows at `staging` (the last device, [row][tap][hidden]) at positions pos .. pos + n - 1 into the
  // drafter's ring, 8 rows a replay of its projection list on the last device (the prefill calls it).
  void drafter_project(const void* staging, uint32_t pos, uint32_t n);
  void flush_projection();   // a deferred commit's projection, now (on the last device)
  Control* hctl() const;
  // Several requests: the selected request's pages up to position `upto` (exclusive) taken from the pool, their table
  // entries written to every device's pool; throws naming `what` when the pool cannot cover them. Nothing with one
  // request.
  void need_pages(uint32_t upto, const char* what);
  // The snapshot runs of [begin, end): kv_runs', or with several requests through the selected request's table.
  std::vector<SnapRun> kv_runs_of(uint32_t begin, uint32_t end) const;
  // Elements [first, first + count) of a per-position allocation on device `dev` (element i: `bytes` B at base + i
  // bytes; a page holds `unit` of them) into `out` - with several requests through the selected request's table, an
  // element of a page it does not hold read as zero (what the one-request engine's unwritten rows hold).
  void read_positions(uint32_t dev, const void* base, size_t bytes, uint32_t unit, uint32_t first, uint32_t count,
                      void* out);

  loader::Q4LoadedModel model_;
  uint32_t max_len_;
  PipelineOptions opt_;
  CaptureOptions cap_;   // the verify lists' override (tests only)
  static constexpr uint32_t kNoVerify = ~0u;
  // A request's state: its devices' stages (buffers, lists), hand-off, the MTP head's buffers (null without it) and
  // their binding into the lists, the iteration's bookkeeping.
  static constexpr uint32_t kNoRows = 0xFFFFFFFFu;
  struct Seq {
    uint32_t index = 0;    // its place in seqs_: its sequence in the KV page pool
    uint32_t kv_end = 0xFFFFFFFFu;   // the positions [0, kv_end) its calls may have written since its reset (all before
                                     // the first)
    // the host-RAM experts on the CPU (null: not asked for, or none in host RAM). Before st: the lists wait on its
    // events and read its host buffers, so it is destroyed after them.
    std::unique_ptr<CpuExperts> cpu;
    std::vector<std::unique_ptr<Stage>> st;
    std::unique_ptr<PipelineLink> link;
    StageLink binding;
    std::unique_ptr<Qwen4ExpMtpBuffers> mtp;
    MtpBinding mtp_bind;
    std::vector<bool> pending;
    bool broken = false;
    uint32_t verify_k = kNoVerify, verify_pos = 0, last_verify_m = 0;
    uint32_t wide_x0 = 0;     // the 16-row list's row 0 id (the commit list's PLE ring reads wide_cur[0])
    bool rings = false;       // the last verify was a wide-form list: its commit runs the commit list
    uint32_t rows_at = kNoRows;   // its first row in the last verify_rows' list while its logits are read from there
    uint32_t rows_g = 0;          // ... of its group's shared rows
    std::vector<uint32_t> draft_ids;
    l0::CmdList* df_pending = nullptr;   // a deferred commit's projection list (its rows already in its session's control)
    [[=gs::Outside("pinned host memory: outside the device plan")]] std::unique_ptr<l0::Mem> host_rows;
    std::unique_ptr<Q4PleStage> ple;   // --n-gram-location ssd: the request's staged PLE rows (null: the table in host memory)
    std::unique_ptr<l0::SyncEvent> ple_ready;   // and the event its lists wait on before the gather (the host signals it)
    // several requests: its buffers' group in each device's lend (Q4LendState::add_request), and whether they hold lent
    // experts now (from its reset until its next call that uses them)
    std::vector<uint32_t> lend_group;   // kNoGroup: the device lends nothing (every expert resident)
    bool lent = false;
  };
  static constexpr uint32_t kNoGroup = 0xFFFFFFFFu;
  // Several requests: the selected request's buffers back from the expert tier, zeroed (before a call that uses them),
  // and lent to it again (after its reset) - each alone (the table rows change under no step).
  void claim();
  void lend_idle();
  void reset_request();   // reset() between them
  // request `r`'s buffers on device `dev` (lend_regions: what it lends to the tier while idle)
  const Qwen4ExpBuffers& seq_buffers(const Seq& r, uint32_t dev) const;
  // Several requests: each device's KV page pool (declared before seqs_: their lists bind it, so it is destroyed after
  // them), the host pool handing out its pages, and the lock its calls take (two requests in flight: each on its thread)
  std::vector<std::unique_ptr<Qwen4ExpPool>> pools_;
  std::optional<KvPool> pool_;
  mutable std::mutex pool_mu_;
  std::vector<std::unique_ptr<Seq>> seqs_;
  uint32_t seq_ = 0;   // the selected request
  Seq& q() const { return *seqs_[bound_serial_ == serial_ ? bound_seq_ : seq_]; }
  // bind()'s, a thread each: the engine by a serial no later engine reuses (an address can be: a thread that bound a
  // destroyed engine would read a stale request in an engine built at the same address)
  static thread_local uint64_t bound_serial_;
  static thread_local uint32_t bound_seq_;
  static inline std::atomic<uint64_t> serials_{0};
  const uint64_t serial_ = ++serials_;
  // steps hold it shared (submit), a prefill alone; the scratch's lend to the tier is taken alone too
  mutable std::shared_mutex run_mu_;
  // the engine whose prefill this thread runs (its block hook's snapshots hold run_mu_ already); null otherwise
  static thread_local const Qwen4ExpEngine* prefilling_;
  // the snapshots' hold: shared, so not under another request's prefill - unless called from this thread's own
  // prefill (its block hook), which holds it alone
  std::shared_lock<std::shared_mutex> snap_lock() const {
    return prefilling_ == this ? std::shared_lock<std::shared_mutex>() : std::shared_lock<std::shared_mutex>(run_mu_);
  }
  // prefill_runs' ending runs whose head is still to run: the slot, its last row of its pass, its prompt's end, and
  // whether the pass is pp's first (its rows the pair's own: Q4PfOwnRows); row kHeadRan: prefill() ran it
  struct PassHead {
    uint32_t slot, row, end;
    bool own;
  };
  static constexpr uint32_t kHeadRan = ~0u;
  std::vector<PassHead> pass_heads_;
  [[=gs::Outside("the debug tap, a device each: memory_use and the plan's debug_tap term count it")]]
  std::vector<std::unique_ptr<l0::Mem>> taps_;
  [[=gs::Outside("the injected selection rows, a device each: host memory, outside the device plan")]]
  std::vector<std::unique_ptr<l0::Mem>> inj_rows_;
  bool drop_next_ = false, injected_ = false;
  size_t ple_pages_checked_ = 0, expert_words_checked_ = 0;
  bool ple_check_ = false;
  uint64_t ple_checked_ = 0, ple_mismatched_ = 0;
  // --n-gram-location ssd: the prompt chunks' staged PLE rows, a slot each (host [C][16][160]; lazy)
  [[=gs::Outside("--n-gram-location ssd: the prompt chunks' staged PLE rows, host memory outside the device plan")]]
  std::vector<std::unique_ptr<l0::Mem>> ple_chunks_;
  double last_tok_per_s_ = 0.0, last_gen_ms_ = 0.0, last_fence_ms_ = 0.0;
  BlockHook block_hook_;           // empty = no hook (uniform chunks)
  PrefillInjector pf_inject_;      // the injected run's lists on prefill
  bool wide_ = false;        // the 16-row list is built
  // verify_rows: a group of up to 4 requests' shared rows - their buffers and queue (16 rows), its lists by the set of
  // the group's requests (slot order; lists8: beside the drafter two requests at 8 rows each), pp beside the drafter
  // device 1's shared rows, their 16-row hand-off and lists (lists1 / lists81) - and its 16 rows of the drafter's row
  // taps. Up to 4 requests one group; past 4 (pp's 8) two, requests group1_.. the second's: a step's verify a list a
  // group (the Qwen4 verify lists are built up to 16 rows), each group's logits in its own shared rows.
  struct RowSet {
    std::unique_ptr<Stage> st, st1;
    std::unique_ptr<PipelineLink> link;
    StageLink bind;
    std::map<std::vector<uint32_t>, CapturedStep> lists, lists8, lists1, lists81;
  };
  std::array<RowSet, 2> rs_;
  uint32_t group1_ = 0;   // the second group's first request (0: one group)
  uint32_t group_of(uint32_t slot) const { return group1_ != 0 && slot >= group1_ ? 1 : 0; }
  struct RowVerify {
    std::vector<uint32_t> order, at;
    uint32_t per = 0;
    l0::CmdList* list = nullptr;
    l0::CmdList* list1 = nullptr;
  };
  RowVerify prepare_verify_group(uint32_t g, const std::vector<Run>& runs,
                                 std::map<uint32_t, std::vector<uint32_t>>& ids);
  // the head's (and the drafter's) device's shared rows of group g
  Stage& rows_last(uint32_t g = 0) const { return rs_[g].st1 ? *rs_[g].st1 : *rs_[g].st; }
  // draft_rows: draft step s of a set of requests (slot order), by (the set, s)
  std::map<std::pair<std::vector<uint32_t>, uint32_t>, CapturedStep> rows_drafts_;
  std::vector<Run> draft_runs_;         // the last draft_rows' runs and the step it is at (read_draft_row_logits_into)
  uint32_t draft_step_ = 0;
  std::vector<Run> rows_runs_;          // the last verify_rows' runs, its argmaxes back to back
  std::vector<uint32_t> rows_ids_;
  bool eight_ = false;       // the 8-row lists are built
  TapDrafter* drafter_ = nullptr;   // on the last device, borrowed
  // The drafter for the calling request: its session selected, held against another request's drafter calls (two
  // requests in flight: the drafter's scratch is one, so its lists run one at a time; a lone request never waits)
  mutable std::recursive_mutex df_mu_;
  std::unique_lock<std::recursive_mutex> df_use() const {
    std::unique_lock lock(df_mu_);
    drafter_->select(q().index);
    return lock;
  }
  // the prefill's tap staging on the last device: the drafter's window() rows of [taps][hidden] bf16
  [[=gs::Outside("the drafter's prompt tap staging: memory_use and the plan's drafter term count it")]]
  std::unique_ptr<l0::Mem> df_staging_;
  // The host route on two cards (PipelineOptions::host_landing): device 0's walk writes its taps' columns into this
  // pinned host twin of df_staging_ (same layout) instead of the last device's memory; df_pull copies them across
  // before a projection reads the rows.
  [[=gs::Outside("pinned host memory: outside the device plan")]]
  std::unique_ptr<l0::Mem> df_staging_host_;
  // The taps device `dev`'s verify lists write: the selected request's drafter taps, or on the host route device 0's
  // through its link's host stage (PipelineLink::tap_stage).
  void* df_taps_of(uint32_t dev) const {
    return dev == 0 && q().link && q().link->tap_stage ? q().link->tap_stage->ptr() : drafter_->taps().ptr();
  }
  // Where device 0's prompt taps go for a staging address (its host twin on the host route; else the address).
  void* df_stage_for(uint32_t dev, void* staging) const;
  // The host route: device 0's tap columns of `rows` staged rows at `staging` from the twin into df_staging_, on the
  // last device's prefill list `cx` (nothing appended on the peer route).
  void df_pull(prefill::Context& cx, const void* staging, uint32_t rows) const;
  // set by prepare_prefill (b70_qwen4exp_prefill) - releases a prefill list waiting on a hand-off that will
  // not come and waits (bounded) for every prefill list to go idle; reset() calls it.
  std::function<bool()> pf_settle_;
  // set by prepare_prefill - pf_lend_(true) points the table rows at the experts copied into the idle prefill scratch
  // once that copy has finished (Q4LendState::lend); pf_lend_(false) says whether some device's copy waits for that.
  // submit() calls it before each step.
  std::function<bool(bool apply)> pf_lend_;
  // set by prepare_prefill - the lent experts back as the load left them (reset_to_load)
  std::function<void()> pf_unlend_;
  // Inside a mid-prompt block hook: the state at the hook's point, save_state's image with the drafter's ring (host;
  // save_state copies it from there, and nothing settles the prefill lists - the devices run the next chunks). Null
  // otherwise.
  const uint8_t* pf_shadow_ = nullptr;
  // inside such a hook: each device's read ahead list (the copy engine), save_kv's copies appended after the copies on
  // it and not waited for - the prefill waits for the lists before it returns
  std::vector<ze_command_list_handle_t> pf_kv_;
  // The state at `pos` as copies into a host image of save_state's layout (the drafter's ring not among them), each
  // tagged with the layer whose walk last writes it before a later chunk does (a GDN layer's state and conv rows, a QSA
  // layer's open block, the PLE layer's ids and ring; the MTP head's: d.layers, the chunk's tail); `ple`: the PLE
  // layer's ids and ring, written by its prologue before that layer's mixer.
  struct ShadowCopy {
    uint32_t device, layer;
    bool ple;
    const uint8_t* dev;
    size_t at, bytes;
  };
  std::vector<ShadowCopy> shadow_copies(uint32_t pos) const;
  // the prefill state, lazy; declared LAST so it (its Contexts, kernels, recordings and link) is destroyed
  // before the buffers it points into. The deleter is set where the state is made (b70_qwen4exp_prefill), so this
  // header names no prefill symbol. pf_dev_bytes_: each device's prefill scratch + prefill link, for memory_use().
  std::vector<size_t> pf_dev_bytes_;
  size_t pf_bytes_ = 0;
  std::unique_ptr<Qwen4ExpPrefillState, void (*)(Qwen4ExpPrefillState*)> pf_{nullptr, nullptr};
};

}  // namespace runtime::qwen4exp
