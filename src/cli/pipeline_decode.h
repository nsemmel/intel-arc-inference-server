#pragma once
// `b70-decode --parallel pp` - the model's layers over two B70s (runtime::PipelineEngine);
// and the prompt's prefill through the two-card chunk pipeline. b70_decode.cc validates every flag first (cli/pipeline_args.h)
// and hands over here before it opens a device; the flow is b70-decode's own, per device:
//
//   1. both devices in one Level Zero context (GPUs 0 and 1 of what the driver shows), and
//      peer access from device 0 to device 1, unless --pp-landing host - refused before the 18 GB load (P4);
//   2. the whole checkpoint loaded onto device 0, as one card loads it;
//   3. the split and max_len: the planner over the LOADED weights (runtime::pp_weights),
//      each device's total + the reserve held to that device's memory; auto picks the
//      split that balances bytes and the length both devices fit;
//   4. layers [s, L), the final norm and lm_head moved to device 1 (runtime::place_stages),
//      the RoPE table re-tabled on both if auto changed the length;
//   5. the prompt: with --prefill / --bench --prefill-length the two-card prefill (
//      each device's prefill scratch planned in step 3), else one decode replay per id; then
//      generate (--ids) or time --tg ids (--bench).
//
// steps 3 and 4 are cli/pipeline_settle.h's (shared with b70-serve --parallel pp), and
// --spec mtp (--ids, greedy) loads the head, plans it on device 1 (PpExtras) and runs
// b70-decode's own speculative loop over the pipeline (`run_mtp`).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/ids_before_bench.h"
#include "cli/max_len.h"
#include "cli/pipeline_args.h"
#include "cli/pipeline_settle.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "runtime/pipeline_engine.h"
#include "runtime/pipeline_place.h"
#include "runtime/pipeline_plan.h"

namespace cli {

struct PipelineDecodeArgs {
  std::string path;
  std::vector<uint32_t> ids;   // the prompt (--ids) or the synthetic depth (--bench)
  bool bench = false;
  uint32_t n = 0, depth = 0, tg = 0;
  MaxLenArg max_len;
  uint32_t trained = 0;        // config.json's context, read before the load for auto
  size_t reserve = 0;
  loader::LmHeadForm lm_head = loader::LmHeadForm::Checkpoint;
  runtime::KvCache kv = runtime::KvCache::Bf16;
  PipelineArgs pipe;
  std::function<void(uint32_t)> check_len;   // b70-decode's prompt + n <= max_len bound
  // --prefill (the prompt through the chunk pipeline) or --bench --prefill-length N
  // (the timed prefill of `depth` synthetic ids, the pp row); `pf` is what both run on and
  // what the plan counts, `chunk` --prefill-chunk (0: the session's chunk cap; above
  // 2048 the cap is 4096, planned).
  bool prefill = false, bench_prefill = false;
  uint32_t chunk = 0;
  runtime::PrefillPath pf = runtime::pp_no_prefill();
  // --spec mtp (--ids only): the head is loaded and placed on device 1, and
  // run_mtp (b70-decode's greedy speculative loop) generates instead of the plain loop.
  bool mtp = false;
  std::function<int(runtime::PipelineEngine&)> run_mtp;
  std::vector<uint32_t> ids_first;   // --ids beside --bench: the prompt run first (cli/ids_before_bench.h), by `prefill`
  bool host_landing = false;   // --pp-landing host: the crossings through pinned host memory (no peer access needed)
};

template <class Redirect>
int run_pipeline_decode(const PipelineDecodeArgs& a) {
  require_two_devices(l0::Context::gpu_count());
  l0::Context d0(cli::active_pair[0]);
  l0::Context d1(d0, cli::active_pair[1]);
  if (!a.host_landing && !d0.can_access_peer(d1))
    throw std::runtime_error(
        "--parallel pp: device 0 cannot access device 1's memory (zeDeviceCanAccessPeer 0 -> 1 "
        "is false), and the hand-off writes it. Peer access needs the P2P-capable kernel and "
        "both cards under one root complex (docs/01-hardware.md); --pp-landing host crosses through host memory "
        "instead");

  loader::LoadedModel full = [&] {
    Redirect redirect;
    return loader::load(d0, a.path, load_len(a.max_len, a.trained), /*mtp=*/a.mtp, a.lm_head);
  }();
  const model::ModelDesc& d = *full.desc;
  const runtime::PpWeights w = runtime::pp_weights(full);
  const std::array<size_t, runtime::kPpDevices> dev{d0.memory_bytes(), d1.memory_bytes()};
  // the chunk cap --prefill-chunk needs, planned
  // on both devices.
  runtime::PrefillPath pf = a.pf;
  if (pf.prefill) pf.chunk_cap = planned_chunk_cap(runtime::prefill_chunk_cap_for(a.chunk, d), d);
  // Steps 3 and 4 (cli/pipeline_settle.h): no hook here - b70-decode has no prefix cache.
  const PpSettled settled = pp_settle(d, w, dev, a.max_len, full.trained_max_len, a.reserve, a.kv,
                                      pf, pp_extras(full, /*hook=*/false), a.pipe);
  const uint32_t split = settled.split, len = settled.max_len;
  a.check_len(len);

  std::vector<loader::LoadedModel> stages =
      runtime::place_stages(d0, d1, std::move(full), split, /*drafter=*/false, a.host_landing);
  if (stages[0].max_len != len) {   // auto loaded at a small length: re-table both
    loader::set_max_len(d0, stages[0], len);
    loader::set_max_len(d1, stages[1], len);
  }
  runtime::PipelineOptions opt;
  opt.host_landing = a.host_landing;
  runtime::PipelineEngine eng(d0, d1, std::move(stages), len, opt, a.kv);
  std::print(stderr,
             "engine: --parallel pp, split {:d}; device 0 layers [0, {:d}): {:d} launches,"
             " {:d} modules; device 1 layers [{:d}, {:d}): {:d} launches, {:d} modules; max_len {:d},"
             " decode attention {}, kv cache {}\n",
             eng.split(), eng.split(),
             eng.step(0).kernel_count, eng.step(0).modules.size(), eng.stage(1).first,
             eng.stage(1).last, eng.step(1).kernel_count, eng.step(1).modules.size(),
             eng.max_len(), "v2",
             runtime::kv_cache_name(eng.kv_cache()));
  if (eng.mtp())   // the head on device 1, the verify lists on both
    std::print(stderr,
               "mtp: the head on device 1; verify lists M = 1..{:d} ({:d} + {:d} launches at every M),"
               " {:d} draft lists of {:d} launches on device 1\n",
               runtime::MtpBuffers::kSlots, eng.verify_step(0, 1).kernel_count,
               eng.verify_step(1, 1).kernel_count, runtime::PipelineEngine::kMaxDraft,
               eng.draft_step(0).kernel_count);
  // the prefill set up before the window (each device's scratch and context, the
  // l0-int8 column scales), so the memory lines below hold it, as one card's do.
  const bool prefill = a.prefill || a.bench_prefill;
  if (prefill) {
    eng.set_prefill_backend(a.pf.backend);
    eng.set_prefill_chunk_cap(pf.chunk_cap);   // the cap the plan counted
    std::print(stderr, "prefill backend: {}, both devices (the chunk pipeline)\n",
               runtime::prefill_backend_name(eng.prefill_backend()));
    notice_int8_prefill(eng.prefill_backend(), *eng.model(0).desc);
    eng.prepare_prefill();
  }
  for (uint32_t i = 0; i < runtime::kPpDevices; ++i)
    std::print(stderr, "{}\n", eng.memory_line(i).c_str());
  if (!a.ids_first.empty()) ids_before_bench(eng, a.ids_first, a.n, a.prefill, a.chunk);

  // the run's own prompt: prefilled under --prefill (--ids) or --prefill-length (--bench)
  const bool own_prefill = a.bench ? a.bench_prefill : a.prefill;
  const auto t0 = std::chrono::steady_clock::now();
  if (own_prefill)
    eng.prefill(a.ids, a.chunk);
  else
    eng.ingest(a.ids);
  const double ingest_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const uint32_t chunk = a.chunk ? a.chunk : eng.prefill_chunk_cap();
  if (own_prefill) {
    const runtime::PipelineEngine::PrefillStats& st = eng.last_prefill();
    std::print(stderr,
               "pp: {:d} ids in {:.1f} ms ({:.2f} t/s) -- --parallel pp, {:d} chunks of {:d}, the first "
               "prefill launch to the first generated id in cur_token; pos {:d}\n",
               a.ids.size(), ingest_ms,
               ingest_ms > 0.0 ? double(a.ids.size()) * 1000.0 / ingest_ms : 0.0, st.chunks,
               chunk, eng.pos());
    // each card's busy time (its chunks' walks, device timestamps)
    // against the wall - the pipeline's rate is the slower card's.
    for (uint32_t i = 0; i < runtime::kPpDevices; ++i)
      std::print(stderr,
                 "pp: device {:d} busy {:.1f} ms ({:.1f}% of the wall), {:.2f} ms per chunk, the "
                 "longest {:.2f} ms; {:d} launches ({:d} expected){}\n",
                 i, st.busy_ms[i], st.wall_ms > 0.0 ? 100.0 * st.busy_ms[i] / st.wall_ms : 0.0,
                 st.chunks ? st.busy_ms[i] / st.chunks : 0.0, st.busy_max_ms[i], st.launches[i],
                 st.expected_launches[i], i == 1 ? " (with the head)" : "");
  } else {
    std::print(stderr, "ingest: {:d} ids in {:.1f} ms ({:.2f} ms/token), pos {:d}\n", a.ids.size(),
               ingest_ms, a.ids.empty() ? 0.0 : ingest_ms / double(a.ids.size()), eng.pos());
  }

  const auto report = [&](uint32_t n) {
    std::print(stderr,
               "generate: {:d} ids, {:.2f} t/s, {:.2f} ms/token ({:.1f}% of it inside the fences)\n", n,
               eng.last_tok_per_s(), n ? eng.last_gen_ms() / n : 0.0,
               eng.last_gen_ms() > 0.0 ? 100.0 * eng.last_fence_ms() / eng.last_gen_ms() : 0.0);
  };
  if (!a.bench && a.mtp && a.run_mtp) return a.run_mtp(eng);
  if (!a.bench) {
    eng.generate(a.n, [](uint32_t id) {
      std::print("{:d}\n", id);
      std::fflush(stdout);
    });
    report(a.n);
    return 0;
  }
  eng.generate(a.tg);
  report(a.tg);
  const double ms_per_token = eng.last_gen_ms() / double(a.tg);
  const char* sha = std::getenv("B70_GIT_SHA");
  if (sha == nullptr || *sha == '\0') sha = "unknown";
  // The single-card row's columns; the tag names the configuration, so the rows of an
  // interleaved one-card / --parallel pp pair sort apart.
  const std::string tags = std::string(a.lm_head == loader::LmHeadForm::Int8 ? " int8-head" : "") +
                           (a.kv == runtime::KvCache::Int8 ? " int8-kv" : "") + " pipeline2-copy-s" +
                           std::to_string(eng.split());
  std::print("| b70-decode {}{} | {:d} | {:d} | {:.2f} | {:.2f} |\n", sha, tags.c_str(), a.depth, a.tg,
             eng.last_tok_per_s(), ms_per_token);
  // the pp row, one card's columns (the validation summary reads a field
  // ending in " pp"), the configuration in the tag.
  if (a.bench_prefill)
    std::print("| b70-decode {}{} {} pp | {:d} | {:d} | {:.1f} | {:.2f} |\n", sha, tags.c_str(),
               runtime::prefill_backend_name(eng.prefill_backend()), a.depth, chunk, ingest_ms,
               ingest_ms > 0.0 ? double(a.ids.size()) * 1000.0 / ingest_ms : 0.0);
  std::print(stderr,
             "(measured, one run. The recorded figure is the median of three on an idle machine;\n"
             " compare it with the one-card row, run interleaved.)\n");
  return 0;
}

}  // namespace cli
