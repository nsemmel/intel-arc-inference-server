# Development: b70-decode

`b70-decode` is the engine without the server. It reads prompt token ids from a file, runs them through the same
prompt pass and decode step as `b70-serve`, and writes the generated ids to stdout, greedy. That makes a run exactly
reproducible: the tests and the reference comparisons use it, `--bench` prints a speed row, and `--profile` times
every launch of the decode step.

```
# 128 ids after a prompt, MTP on
./build/src/cli/b70-decode <snapshot-or-repo> --ids prompt.ids --prefill --n 128 --spec mtp

# a speed row: 256 ids generated after 4,096 ids of context
./build/src/cli/b70-decode <snapshot-or-repo> --bench --depth 4096 --tg 256
```

## Flags

The usual flags:

| flag | default | what it does |
|---|---|---|
| `--ids FILE` | - | prompt ids, whitespace-separated; generated ids go to stdout |
| `--n N` | - | ids to generate |
| `--prefill` | off | run the prompt through the chunked prefill |
| `--spec auto\|off\|mtp\|dflash`, `--spec-max K` | `off` | as for `b70-serve` ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--max-len L\|auto`, `--parallel auto\|1\|pp\|tp`, `--kv-cache`, `--prefill-backend` | `16384`, ... | as for `b70-serve` ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--layers N\|auto` | - | load only the first N layers (Kolibri-1, Qwen3.8-Flash-Next) |
| `--host-experts auto\|gpu\|cpu` | `auto` | as for `b70-serve` ([17-running-models.md](17-running-models.md#b70-serve-flags)) |
| `--draft-model PATH` | - | `--spec dflash`'s drafter: Qwen3.8's (required) or Inkling 2 Mini's DFlash 2 (packed int4 g64 export or bf16 release, loaded as int8) |
| `--max-num-seqs N` | `1` | Qwen3.8-Flash-Next: the engine `b70-serve --max-num-seqs N` runs (N requests' state on one KV page pool), request 0 timed alone |
| `--n-gram-location ssd\|ram\|auto` | `ssd` | as for `b70-serve`; with `ssd`, `--ids` also checks every step's n-gram table row ids against the card's |

Developer flags:

| flag | default | what it does |
|---|---|---|
| `--bench` | - | time `--tg` generated ids after `--depth` ids of context (or a `--prefill-length N` prompt); prints a markdown row |
| `--depth D` | `4096` | context before decoding, for `--bench` / `--profile` |
| `--prefill-length N` | - | `--bench`, exclusive with `--depth`: prefill N ids and print the prefill row too. Qwen3.8-Flash-Next takes a comma list (`2048,8192,32768`): each length on one load, from the loaded state |
| `--tg N` | `256` | ids to generate in `--bench` |
| `--prefill-chunk C` | `2048` | positions per prefill chunk, at most 4096 (Qwen3.8-Flash-Next: at most 16384, the buffers planned for the width) |
| `--profile`, `--steps N`, `--repeats R` | -, `32`, `1` | per-launch timing of the decode step |
| `--pipeline-split auto\|N` | `auto` | with `pp`: where the layers are cut |
| `--dump-taps FILE` | - | Inkling 2 Mini (one card) or Qwen3.8-Flash-Next (one card or `pp`; `--ids` and `--dump-taps` take comma lists there, one output a prompt): write the drafter's tap rows (the prompt's last 2048 positions and each generated one), the head's top 64 logits and their log-sum-exp, for an offline drafter acceptance measurement |
| `--spec-fixed-k` | off | `b70-serve`, MTP and DFlash: draft `--spec-max` ids every round and verify them all, instead of the count the measured round costs pick. The adaptive count follows timings, and verify lists of different widths can round a near tie differently, so two builds can write different text from the same greedy request; with the count fixed both sides of a served A/B write the same text. For A/B ratios only - a served number for the README or the benchmarks comes from a default run, and a change that works by moving the adaptive count's choice does not show under it |
| `--prefill-chunk N` | the planned width | `b70-serve` with several requests (`--max-num-seqs` above 1, `--parallel replica`): the most prompt ids one request gets in a prefill call and the rows of a prompt pass, a multiple of 64 up to the width the engine planned. For A/Bs of the width, also switched in place (`POST /v1/control/reconfigure`) |
| `--plan` | off | Inkling 2 Mini: print the memory plan from the checkpoint's headers (both cards' with `--parallel pp` or `tp`; with `--max-len`, `--spec`), then exit |

Environment variables (test switches, tool settings, the Hugging Face cache): [environment-variables.md](environment-variables.md).

## Building on AArch64

The same CMake build runs on an AArch64 host: CMake picks `-march=armv8.2-a` there in place of `-march=broadwell`,
and finds Level Zero through pkg-config, so a runtime installed outside `/usr` needs `PKG_CONFIG_PATH`. The CPU experts' base kernel is NEON there: `cpu_expert_test` and
`cpu_expert_q4_test` run it, and `cpu_expert_bench --isa avx512` picks the AVX-512 kernel while any other value runs
the base kernel (AVX2 on x86-64, NEON on AArch64).
