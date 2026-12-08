# Running the models

This is the practical guide to running the engine. For each model it gives the commands, the context length you get
and how fast it runs. Read it if you want to serve a model; read [04-architecture.md](04-architecture.md) if you want
to know how the engine works.

Qwen3.8-27B comes first, because everything is tuned for it. Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini and
Kolibri-1 follow.
Every `b70-serve` flag is listed below, `b70-decode`'s in [18-development.md](18-development.md), and environment variables in
[environment-variables.md](environment-variables.md).

## How to read the numbers

- Prefill (reading the prompt) speeds are the prompt pass alone, on a 4,096-token prompt unless a row says otherwise.
- Decode (writing the answer) speeds use MTP speculative decoding with prompt lookup on, which are the defaults. They
  are measured on the golden code, prose and tool-call prompts, 256 generated tokens each, and given as
  `code / prose / tool calls`
- With several requests at once, the figure is their total.
- Context lengths are what the memory planner gives per card with the MTP head loaded, at the default 1.5 GB reserve
  on the 32.53 GB card.

The headline numbers are the same as in the [README](../README.md#performance).

## b70-serve flags

`b70-serve`:

| flag | default | what it does |
|---|---|---|
| `<snapshot-or-repo>` | required | a Hugging Face repo id in the local cache, or a snapshot directory; never downloads |
| `--max-num-seqs N` | `1` | how many requests run at once. They share the card's KV cache, and any one may use all of it; two cards run a model copy each, with its own cache. Up to 4 per card. `--parallel tp`: up to 8 (4 with `--spec dflash`) on one model copy and one KV cache split over both cards. Qwen3.8-Flash-Next: 2 to 4, on `pp` or `tp`. Qwen4-35B-A3B: up to 4 on one card, 8 on two cards (`tp`, `pp` or `replica`). Inkling 2 Mini: up to 4 a card; `tp` 8 (4 with its DFlash 2 drafter); with that drafter or none |
| `--max-len auto\|L` | `auto` | context length (the most one request may use with `--max-num-seqs`). `auto`: the largest that fits, up to the model's trained context |
| `--parallel auto\|1\|tp\|replica\|pp` | `auto` | `tp`: every layer split over both cards (one request; needs peer-to-peer between them, or `--tp-landing host`). `replica`: a model copy per card (no peer access needed). `pp`: the layers split between the cards, for models that do not fit one card (needs peer access from card 0 to card 1, or `--pp-landing host`). `1`: one card. `auto`: Qwen3.8 on two cards runs `tp` at one request and `replica` above one; Qwen3.8-Flash-Next and Qwen4-35B-A3B on two cards run `tp` at one request and `pp` above one (name `--parallel 1` or `replica` for the other forms); a model that fits one card runs on one |
| `--tp-landing peer\|host` | `peer` | With `--parallel tp` only (not `auto`). `peer`: each card writes its half into the other card's VRAM; needs peer access. `host`: for two cards without peer access, such as behind a root complex that does not route peer-to-peer (Ampere Altra): each half lands in pinned host memory both cards read, and the prompt pass crosses in two copies through host stages. Qwen3.8, Qwen3.8-Flash-Next, Qwen4-35B-A3B and Inkling 2 Mini, with speculative decoding, except Qwen4-35B-A3B's DFlash 2 drafter with several requests. For `pp` see `--pp-landing` |
| `--pp-landing peer\|host` | `peer` | With `--parallel pp` only (not `auto`). `peer`: card 0 copies the hand-off into card 1's VRAM; needs peer access. `host`: for two cards without peer access: the hand-off (and beside a DFlash drafter card 0's taps) crosses in two copies through pinned host memory, decode and the prompt pass alike. Qwen3.8, Qwen3.8-Flash-Next, Qwen4-35B-A3B and Inkling 2 Mini, with their proposers and with several requests where `pp` takes them; not Kolibri-1 |
| `--pipeline-split auto\|N` | `auto` | `pp`: device 0 runs layers [0, N) (`auto`: the split whose heavier card holds the fewest bytes). An override for experiments; under `--parallel auto` it means `pp` |
| `--spec auto\|off\|mtp\|dflash` | `auto` | speculative decoding: a proposer guesses tokens, the model checks them all in one pass; the output never changes. `auto` is the model's MTP head (no extra memory); for Qwen3.8-27B and Inkling 2 Mini it is their DFlash 2 drafter when it is downloaded (taken from the Hugging Face cache; Qwen3.8-27B keeps MTP above 4 requests a card), for Qwen3.8-Flash-Next its DFlash 2 drafter on `--parallel pp` and `tp`, for Qwen4-35B-A3B its DFlash 2 drafter in every mode, also with several requests (up to 4 a card, 8 on two cards) - the startup line says which. `dflash` (with `--draft-model`) names the draft model: faster, but its weights take ~1.2 GB of the context's memory; it also copies repeats of earlier text |
| `--spec-max K` | the most | the proposer's cap on guesses per step: 1 to 3 with `mtp`, 1 to 7 with `dflash` |
| `--draft-model PATH` | none; required with `--spec dflash` for Qwen3.8 (`--spec auto` finds it) | the draft model: `urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound` (our packed int4 drafter, 1.21 GB of the context's memory). Qwen3.8-Flash-Next and Qwen4-35B-A3B take their drafter from the Hugging Face cache when it is not named: `urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound`, `urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound` (our int4 exports), else the bf16 release each was made from (int8 at load) |
| `--kv-cache bf16\|int8` | `bf16` | how the context is stored; `int8` halves it (more context, more requests) |
| `--prefill-backend l0\|l0-int8` | `l0` | the prompt pass: bf16, or int8 on the matrix engines (faster; Qwen3.8, Qwen3.8-Flash-Next and Qwen4-35B-A3B). On Qwen3.8 `int8` means every prompt linear, the context (it implies `--kv-cache int8`) and the attention scores in int8: 40-47 % faster prompts; measured against the bf16 pass, the most likely next token differs at 3 of 585 positions and 0 of 12 long exact-copy tool calls changed |
| `--prefix-cache-gb auto\|N` | `auto` | the prefix cache in pinned system RAM, locked against swap when `ulimit -l` covers it; `auto` = the smallest of 32 GiB, half the RAM and what is free minus 8 GiB, off below 4 GiB; `0` = off |
| `--prefix-split-last` | off | for chat clients that drop the reasoning (opencode): the next turn is a prefix cache hit exactly where it diverges. On for agentic sessions, off for benchmarks |
| `--reasoning-budget N` | `-1` | chat requests: the most tokens of reasoning before the server writes the close of the reasoning and the model answers (llama.cpp's flag). `-1`: no cap, `0`: no reasoning at all. A request's own `reasoning_budget_tokens` (llama.cpp), `thinking_budget_tokens` (its alias) or `thinking_token_budget` (vLLM) wins; `-1` there means the flag's value |
| `--host H`, `--port P` | `0.0.0.0`, `8000` | where it listens |
| `--log-requests DIR` | off | one JSON file per request: timings, body, ids, text (with reasoning: its ids and the time its last id came) |
| `--session-record` | off | record each request's token ids under `~/.cache/b70/session-lookup` (at most 256 MiB per vocabulary, oldest first); nothing leaves the machine. For a server one person uses: on a shared server one user's speed can reveal whether a text was in another's sessions |
| `--session-lookup` | off | draft repeats from earlier recordings and tracked files named with `b70-lookup add-tree`, wherever the drafter supports prompt lookup. Works independently of `--session-record`. The server builds and refreshes the store while idle. |
| `--layers N\|auto` | - | Qwen3.8-Flash-Next only: serve its first N layers |
| `--host-experts auto\|gpu\|cpu` | `auto` | Qwen3.8-Flash-Next: how experts held in host RAM are served. `auto` picks per step from a startup measurement, `gpu` reads them over PCIe into the card, `cpu` computes them on the CPU. Same output either way |
| `--weights-cache DIR` | off | Qwen3.8-Flash-Next: keep its repacked weights in `DIR` (67.6 GB for `--parallel tp`, 66.7 GB for one card or `pp`), so a later load of the same checkpoint and layout reads them instead of repacking every layer. On a PCIe 3.0 NVMe a tp load takes 42 s instead of 70 s (67 s instead of 78 s with `--n-gram-location ram`, which reads its table from the same drive), `pp` 78 s instead of 84 s. The first load writes the entry and takes longer (about 5 minutes on a drive that writes ~400 MB/s). A new engine version whose repacking changed, or another checkpoint, writes a new entry in place of the old one. Other models load in 10-20 s and ignore it |
| `--n-gram-location ssd\|ram\|auto` | `ssd` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: where the n-gram table is kept (Flash-Next's is 51.8 GB). `ssd` leaves it in the model's `ple-int8/` folder and pins only its scales and a row cache; each step reads the rows it needs from the drive, so it wants a fast NVMe (on a PCIe 3.0 x4 NVMe prompts run within about 1 % of `ram`, decode past 32k about 5 % slower, and 51 GB less host memory is pinned). `ram` pins it in host memory. `auto` takes `ram` when host memory holds the table, the experts and a 16 GiB margin, else `ssd`. Same output either way. A rotational disk is refused under `ssd` |
| `--spec-fixed-k` | off | developer: draft `--spec-max` ids every round and verify them all, instead of the count the measured round costs pick; for A/B ratios only ([18-development.md](18-development.md)) |
| `--prefill-chunk N` | the planned width | developer, several requests: the most prompt ids one request gets in a prefill call ([18-development.md](18-development.md)) |

`b70-decode` (benchmarks, profiles, decoding from token ids) and the environment variables: [docs/18-development.md](18-development.md).

## Before you start

Build as in the README (`cmake`, then `ctest`). The engine never downloads anything, so fetch each checkpoint into the
Hugging Face cache once:

```sh
hf download <org>/<name>
```

There are two command-line tools:

| tool | what it does |
|---|---|
| `b70-serve` | the OpenAI-compatible server |
| `b70-decode` | greedy decoding from token ids, benchmarks and profiles |

Both take either a repo id, looked up under `$HF_HOME` (default `~/.cache/huggingface`), or a snapshot directory.

### Hardware

The engine runs on one or two Intel Arc Pro B70 cards (PCI id 0xE223); an Arc Pro B65 runs with a note that it is
untested. Before reading any weight, a hardware check confirms the vendor, the device id, the Xe-core count and, with
two cards, that they are the same model with peer access (`--parallel replica` runs without it, and `tp` and `pp` with `--tp-landing host` / `--pp-landing host`). Peer access means one card can write straight into the
other's memory; tensor parallel depends on it. An Arc Pro B60 runs only under `ALLOW_B60_EXPERIMENT=1`, with a startup disclaimer: experimental, not yet properly
tested, no guarantees. Mixed card models are refused.

One card is device 0, and two cards are devices 0 and 1 of what `ZE_AFFINITY_MASK` exposes. So
`ZE_AFFINITY_MASK=1` runs on the second card alone.

### One process, one model

One server process serves one model. The prefix cache belongs to that process. It keeps the state of earlier prompts
in host memory, so a conversation's next turn does not reprocess its whole history.

### Connecting a client

Point opencode, or any other OpenAI-compatible client, at `http://<host>:8000/v1`. The server lists the model under its
repo id (or the snapshot directory's name) and answers to any model name in a request.
A request without `temperature`, `top_p` or `top_k` samples with the model's `generation_config.json` defaults
(printed at startup); a request's own fields win, and `"temperature": 0` is greedy.

The port is open from startup: `GET /health` answers 503 `{"status":"loading"}` while the model loads and 200
`{"status":"ok","model":"<id>"}` once requests are served (the default readiness check of llama-swap and similar);
until then every other route but `GET /version` answers 503. Once the server listens, it asks GitHub for the latest
release in the background and prints one line when a newer one is out; offline, or on any failure, it prints nothing
(there is no flag). `POST /tokenize` (a `prompt`, or chat `messages`
rendered as a chat request's) and `POST /detokenize` (`tokens`) follow vLLM's.

### Switching settings without a reload

`POST /v1/control/reconfigure` switches the settings that only change how the loaded model runs, like
`nginx -s reload`: the requests already running or queued finish, the change is applied, one log line says what changed
(`b70-serve: reconfigured in place: --spec mtp -> off`), and the requests after it are served with the new setting -
the same output as a server started with it. The prefix cache starts empty, as at startup. The keys are the flags
without `--`, the values as on the command line:

| Key | Switches |
|---|---|
| `spec` | the proposer the server started with (`mtp`, `dflash`; `auto` when it started with `auto`) and `off`. The MTP head or the draft model stays loaded while off; switching to another proposer needs a restart. |
| `spec-max` | the proposer's drafts per iteration, from 1 up to the value it started with |
| `host-experts` | `auto`, `gpu`, `cpu` (Qwen3.8-Flash-Next with experts in host memory, started with `auto` or `cpu`) |
| `prefix-cache-gb` | the prefix cache's size, from 0 (off) up to the size it started with (`auto`: that size) |
| `prefill-chunk` | several requests only: the most prompt ids one request gets in a prefill call and the rows of a prompt pass, a multiple of 64 up to the width the engine planned (`auto`) |
| `spec-fixed-k` | several requests only: `true` / `false`, as `--spec-fixed-k` |

```sh
curl -s localhost:8000/v1/control/reconfigure -d '{"spec": "off"}'
# {"applied":[{"from":"mtp","setting":"spec","to":"off"}],"refused":[]}
curl -s localhost:8000/v1/control/reconfigure -d '{"spec": "mtp", "kv-cache": "int8"}'
# {"applied":[{"from":"off","setting":"spec","to":"mtp"}],
#  "refused":[{"reason":"needs a restart: it changes the memory plan","setting":"kv-cache"}]}
```

Every other flag (`--kv-cache`, `--max-len`, `--max-num-seqs`, `--parallel`, `--prefill-backend`, the model, ...) is
refused with the reason it needs a restart; the other keys of the same request still apply. `--prefill-backend` too:
the prompt pass's buffers (and with `l0-int8` the KV cache's form) are planned for the pass the server started with.
On a server of several requests at once (`--max-num-seqs` above 1, `--parallel replica`) the change waits until every
running request has finished, then every request slot goes back to the state the load left. There `spec` off keeps
the drafter's engine stepping without drafts, which is not a server started with `--spec off`: on Qwen3.8 (one card, 4
requests) 22 of 39 requests wrote other text and decode ran 9 % slower than such a server - start one for an off number. The route answers
clients on the same machine only (a loopback address; 403 otherwise), and 409 on Kolibri-1, which switches nothing in
place.

`POST /v1/control/reset` puts the server back to the state the load left: the session (every request slot) reset, the
prefix cache and prompt lookup's history emptied, and on Qwen3.8-Flash-Next the experts lent to the idle prefill
scratch as at load - a timed run starts cold without a reload. On Qwen4-35B-A3B the reset zeroes the KV, its scales and
the indexer keys at the positions that were written only. It answers 409 while a request runs, and 403 to other
machines.

### `--prefix-split-last` for agentic sessions

Chat clients that drop the model's reasoning from the history (opencode does) change the prompt right after the last
turn. `--prefix-split-last` makes each next turn a prefix cache hit exactly where it diverges. Use it for agentic
sessions and leave it off for benchmarks. Every agentic recipe below includes it.

## Qwen3.8-27B

```sh
hf download urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
Q=urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ
```

### One card

| recipe | context | speed |
|---|---:|---|
| default, bf16 KV cache (sized for 4096-row prompt chunks, the faster prompt pass) | 146,944 | 138 / 57 / 100 t/s, prefill 1,908 t/s at 3,931 tokens, MTP on |
| full context: int8 KV cache | 262,144 | not measured |
| faster prefill (opt-in): int8 prompt pass (brings the int8 cache; sized for 4096-row prompt chunks, `--max-len 262144` for the full context) | 245,504 with the DFlash drafter | prefill 2,947 t/s at 3,909 tokens, DFlash |
| four requests at once: `--max-num-seqs 4` | one pool of 118,784 (bf16 cache) or about 219k (int8 cache, computed) shared by the four; any one may use all of it | 74 / 111 / 134 t/s total at 1 / 2 / 4 requests (int8 cache) |

```sh
./build/src/cli/b70-serve $Q --parallel 1 --prefix-split-last                                 # default
./build/src/cli/b70-serve $Q --parallel 1 --kv-cache int8 --prefix-split-last                 # full context
./build/src/cli/b70-serve $Q --parallel 1 --prefill-backend l0-int8 --prefix-split-last       # faster prefill (opt-in)
./build/src/cli/b70-serve $Q --parallel 1 --max-num-seqs 4 --kv-cache int8 --prefix-split-last # 4 requests
```

On a machine with one card, `--parallel 1` can be left out.

The int8 prompt pass runs every prompt linear, the context (the KV cache) and the prompt's attention scores in
int8, and prints its measured cost at startup: on long tool calls that copy exact text, none of 12 differed from the
bf16 pass, and the most likely next token differed at 3 of 585 positions ([16-int8-prefill.md](16-int8-prefill.md)).
It turns `--kv-cache int8` on; an explicit `--kv-cache bf16` beside it is refused.

### Two cards

| recipe | mode | context | speed |
|---|---|---:|---|
| one session, fastest (the default) | `tp`: every layer split over both cards; needs peer access | 262,144 (bf16 cache) | 123 / 74 / 115 t/s; prefill served with DFlash 2 (4k) 2,500 t/s, 2,564 with `--prefill-backend l0-int8` (2,958 at 32k) |
| two sessions at full context: `--max-num-seqs 2` | `replica`: a model copy per card, one request each | 146,944 (bf16) or 262,144 (int8) each | 164 / 108 / 144 t/s total |
| most requests at once: `--max-num-seqs 8` | `replica`, 4 requests per card | a pool per card: 118,784 (bf16) or about 219k (int8, computed) shared by its four | 342 / 300 / 233 t/s total at 8 requests, 282 / 189 / 206 at 4 |
| most KV room: `--parallel tp --max-num-seqs N` (2..8) | `tp`: one model copy split over both cards, the requests on one KV cache split by heads over them | one pool for all N, the planner's size (about 497k positions at N = 4 with MTP, bf16 cache, computed) | not measured |

```sh
./build/src/cli/b70-serve $Q --prefix-split-last                                    # one session, tp
./build/src/cli/b70-serve $Q --max-num-seqs 2 --kv-cache int8 --prefix-split-last   # two sessions, full context each
./build/src/cli/b70-serve $Q --max-num-seqs 8 --kv-cache int8 --prefix-split-last   # up to 8 requests
```

How several requests share a card with `--max-num-seqs N`:

- The requests share one pool of KV cache pages (2,048 tokens each). Any one request may grow to the whole pool, up
  to the model's 262,144 tokens or `--max-len`, while the others are short or idle. Startup prints the pool, for
  example `kv pool: 66 pages of 2048 (135168 tokens) shared by 4 requests; one request up to 135168`.
- A finished conversation keeps its pages until a new request needs them. Then the one idle longest gives them back
  first; its next turn comes back from the prefix cache (a 123,000-token session in about 1 s) instead of being read
  again.
- With every request running and no page left, the newest request pauses: its state goes to the prefix cache, its
  pages back to the pool, and it resumes from there when pages free (the log says `kv pool full with no idle
  session - ... paused`). Without the prefix cache the request that needs one more finishes with `length`, and the
  log says `kv pool full: ... --kv-cache int8 or a smaller --max-num-seqs gives a request more`.
- Requests that start with the same tokens read the same pages for that start (the prefix cache's blocks) instead of
  copying them; a request that writes into such a page gets its own copy first.
- On two cards each card has its own pool, card 0 taking the odd request. A request goes to the card holding its
  conversation, else to the card with the most free pages. Under `--parallel tp` there is one pool for both cards:
  every page holds the same positions on each card, each card its half of the KV heads, and a prompt being read
  stalls every running request for its chunk.
- Beside the DFlash drafter (`--spec dflash`) the requests share the pool the same way; every request has its own
  drafter session of a fixed size, whatever its length.
- An explicit `--max-len` that does not fit is refused at startup, with the numbers.
- Each card steps on its own: a card whose request runs one id a step does not wait for the other card's longer
  verify.
- Greedy output under `replica` can differ from run to run with MTP: the head's per-step draft choice learns its
  calibration on each card from the requests that card served, and which card serves a request depends on timing.
  Each request is still exactly what that card's engine gives it.
- `tp` serves one request at a time.

### Two cards, pipeline parallel

Pipeline parallel (`--parallel pp`) splits the layers between the cards: the first card runs the first half, the
second card the rest. It is meant for models that do not fit one card. Qwen3.8 fits one card even at full context, so
it gains nothing here, but it runs. Each card holds about half the model, so `--max-len auto` reaches the trained
262,144 tokens, MTP included. One request is no faster than on one card.

The hidden state crosses from the first card to the second by a device-to-device copy. The MTP head runs on the second
card with its own copy of the embedding (2.54 GB). `--parallel auto` picks `pp` by itself when the model and the
requested `--max-len` do not fit one card and `tp` does not apply.

```sh
# an agentic session over both cards as pipeline parallel: 262,144 tokens with MTP and the int8 cache
./build/src/cli/b70-serve $Q --kv-cache int8 --parallel pp --prefix-split-last
# b70-decode: the same ids as on one card, greedy, with MTP across the split
./build/src/cli/b70-decode $Q --ids tests/golden/prompts/prose.ids --n 64 --prefill --parallel pp --spec mtp
```

At startup it prints the split (`split: auto -> N`), the plan for each card and both cards' memory lines, plus
`parallel: auto -> ...` when `auto` made the choice.

### The DFlash draft model

DFlash is a small separate draft model. Each step it drafts a block of up to 7 tokens from Qwen3.8's own hidden states
(the outputs of layers 5, 19, 33, 47 and 61), and the main model then checks them. Its weights take memory the
context would otherwise use; `--spec mtp` keeps the MTP head for the longest context.

`b70-serve --spec auto` (the default) takes it when it is in the Hugging Face cache (the int4 export first), in every
mode, up to 4 requests a card. `--spec dflash` needs an explicit `--draft-model`; without one, `b70-serve` and
`b70-decode` refuse and name the recommended drafter:

| `--draft-model` | size | notes |
|---|---:|---|
| `urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound` | 1.21 GB | our int4 export, loaded as shipped; the recommended one. Draft pass 4.41 ms at a 4,096-token context |
| `z-lab/Qwen3.8-27B-DFlash2` | 2.05 GB | the bf16 original, quantised to int8 at load. Draft pass 6.20 ms |

The int4 drafter accepts slightly fewer tokens per round than the int8 one (0.016 fewer, pooled over the test
prompts) and is faster overall.

```sh
hf download urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound   # once
D=urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound

# one card, with prompt lookup inside
./build/src/cli/b70-serve $Q --parallel 1 --prefix-split-last --spec dflash --draft-model $D
# one card with the int8 KV cache
./build/src/cli/b70-serve $Q --parallel 1 --spec dflash --kv-cache int8 --draft-model $D
# one card, up to four requests at once, sharing the card's KV cache
./build/src/cli/b70-serve $Q --parallel 1 --max-num-seqs 4 --kv-cache int8 --spec dflash --draft-model $D
# two cards, two sessions: a drafter on each card
./build/src/cli/b70-serve $Q --max-num-seqs 2 --spec dflash --draft-model $D
# two cards, tensor parallel: the drafter split over both cards
./build/src/cli/b70-serve $Q --parallel tp --spec dflash --draft-model $D
# two cards, the layers split: the drafter on the second card
./build/src/cli/b70-serve $Q --parallel pp --spec dflash --draft-model $D
# greedy without the server (one card)
./build/src/cli/b70-decode $Q --ids tests/golden/prompts/code.ids --n 256 --prefill \
    --spec dflash --spec-max 7 --draft-model $D
```

| setup | code / prose / tool calls, t/s |
|---|---|
| one card, one request | 164 / 65 / 111 |
| two cards `replica`, two requests (total) | 317 / 127 / 191 |

Under `--parallel tp` one session runs faster than on one card (both rows in docs/benchmarks.md).

Context with the drafter loaded:

| drafter | bf16 KV cache | int8 KV cache |
|---|---:|---:|
| int4 (recommended) | 158,208 | 262,144 |
| int8 | 145,664 | 254,976 |

Several requests on a card (`--max-num-seqs`, up to 4 per card):

- Each request keeps its own drafter context.
- A request alone drafts up to 7 tokens, as with one slot. Several share one draft pass of 8 rows: 3 tokens each for
  two requests, 1 each for four.
- Against `--spec mtp` in the same mode (one card, int8 KV cache) it is 1.15x with one request, 1.12x with two and
  0.97x with four.
- The requests share the card's KV cache pages as without the drafter: any one may grow to the whole pool.
- This multi-request DFlash mode supports Qwen3.8 with up to four requests per card.

The prefix cache keeps the drafter's context (41.9 MB) with every snapshot. A conversation that gets a prefix cache
hit at the end of a prompt or of a request therefore drafts exactly as an unbroken one would. A hit at a snapshot
inside a long prompt drafts worse, never differently, until 2,048 new positions have refilled the drafter's window.

How the drafter's acceptance was measured, and how to repeat it: [tools/oracle/README.md](../tools/oracle/README.md),
section "The DFlash P0".

### Benchmarks and greedy runs

```sh
./build/src/cli/b70-decode $Q --bench --prefill-length 4096 --tg 256           # prefill 4096, then decode 256
./build/src/cli/b70-decode $Q --bench --prefill-length 4096 --tg 32 --parallel tp
./build/src/cli/b70-decode $Q --ids tests/golden/prompts/prose.ids --n 64 --prefill --spec mtp > out.ids
./build/src/cli/b70-decode $Q --profile --depth 4096 --steps 32 --repeats 5    # per-launch decode timing
# greedy ids, then the engine reset to its loaded state and the bench, on one load (ids first on stdout, then the rows)
./build/src/cli/b70-decode $Q --ids tests/golden/prompts/prose.ids --n 64 --bench --prefill-length 4096 --tg 256
```

`b70-decode` defaults to one card, `--max-len 16384` and no speculative decoding, so its rows stay comparable over
time. [15-step-anatomy.md](15-step-anatomy.md) explains how to read `--profile`

To benchmark a running server with llama-benchy, start it without `--prefix-split-last` (that flag is for sessions):

```sh
uvx llama-benchy --base-url http://<host>:8000/v1 --model <repo id> \
    --pp 4096 --tg 256 --concurrency 1 --depth 1 --no-cache --exact-tg --latency-mode generation \
    --extra-body temperature=0
```

Its `tg` and `pp` figures read the same way as against vLLM, because the server sends the role frame with the first
token, after prefill, as vLLM does. Its `pp` includes HTTP; `b70-decode --bench --prefill-length` gives the
device-side prefill time.

`b70-decode --ids` takes whitespace-separated token ids made with the checkpoint's own tokenizer. To make them, and to
turn output ids back into text (needs `transformers`; `<snapshot>` is the snapshot directory in the cache):

```sh
python3 tools/oracle/tokenize.py <snapshot> encode prompt.txt > prompt.ids
python3 tools/oracle/tokenize.py <snapshot> decode $(cat out.ids)
```

`tests/golden/prompts/{prose,code,cjk}.ids` are ready-made ids for Qwen3.8's tokenizer.

## Speculative decoding

In speculative decoding a proposer guesses the next few tokens, and the main model checks them all in one pass (a
verify step of several rows). Every correct guess is a token almost for free, and the output does not change. `--spec`
picks the proposer:

| `--spec` | what proposes | where |
|---|---|---|
| `auto` (the default) | the model's own MTP head where it has one (Qwen3.8, Flash-Next); Inkling 2 Mini's drafter; off for Kolibri-1 | every run mode |
| `mtp` | the MTP head, up to 3 tokens a step | every run mode |
| `dflash` | DFlash, a small draft model, up to 7 tokens a step (Qwen3.8; Kolibri-1 with its DSpark drafter); Qwen3.8-Flash-Next's and Qwen4-35B-A3B's DFlash 2 drafters, up to 7 | one card, `replica`, `tp`, `pp`; needs `--draft-model` for Qwen3.8 (Qwen3.8-Flash-Next: one card, `pp` and `tp`; Qwen4-35B-A3B: one card, `replica`, `pp` and `tp`; both take the drafter from the HF cache) |
| `off` | nothing | |

MTP (multi-token prediction) is a small head built into the model that predicts the following tokens. `auto` uses it
because it costs no extra memory, so the full context stays available. The adaptive form picks, per request, how many
tokens to draft from that request's recent acceptance; `--spec-max` caps it.

### Prompt lookup

Prompt lookup copies repeats of earlier text. Where the answer repeats 8 or more tokens of earlier text, the tokens
that followed that text last time are checked instead of the proposer's guesses:

- up to 3 tokens inside MTP, up to 7 inside DFlash (where the repeat must lie outside the drafter's own 2,048-token
  window);
- it runs inside MTP on one card (with several requests too), on each card of `--parallel replica` and for
  Qwen3.8-Flash-Next on `--parallel pp` and `--parallel tp`; inside DFlash on one
  card with one request at a time, under `--parallel tp`, and on each card of `--parallel replica` with one request per
  card; elsewhere the proposer drafts as usual.

On one card inside MTP, a long copied run is checked in lists of 16, 32 or 64 rows, chosen as the copy goes. Pure
copying runs at 636-650 t/s, against 356-364 with 16 rows only. Prompts that edit or copy code run 1.173x the 16-row
speed, with identical output ids.

Lookup is always on inside the proposer; it has no value or switch of its own.

### How speculative output is judged

The verify rows run other kernels than a plain step: the small-batch GEMM `gemm_sm` instead of the one-row GEMV, and
a DPAS (the card's matrix-multiply instruction) attention kernel at depth. These round the last bf16 digit
differently, so speculative output is not compared bit for bit with plain decoding.

Instead the f32 judge grades it (`tests/server/spec_judge.h`, see [14-golden-gate.md](14-golden-gate.md)). A
speculative stream passes when it is no further from a float32 reference than plain decoding on the same context, or
when every miss is a near-miss, within 10 bf16 ulps of the reference's top choice. Plain code paths are still checked
bitwise.

## Which models, and what each supports

- Qwen3.8-27B is the model in focus, with every feature and every measured row: prefill, decode, depth, prefix
  cache, MTP, DFlash, tensor parallel.
- Qwen3.8-Flash-Next is served whole on two cards from our own export, with its routed experts partly in host memory
  (the expert tier). Tensor parallel is the default; pipeline parallel is faster at prefill and slower at decode.
- Qwen4-35B-A3B is served on one card, as `tp`, `pp` and `replica`, from our own int4 export with its DFlash 2 drafter,
  with several requests at once and up to 1,048,576 positions on two cards.
- Inkling 2 Mini is served on one card, as `replica`, as `pp` (two cards, for a longer context and a faster long
  prompt) and as `tp` (two cards, one faster session), from the release's own expert codes, with its own drafter.
- Kolibri-1 is supported by the code but not tuned, and has no speed rows.
- Muse-Glimmer and Agnes 3.0 Flash are not supported. A `config.json` naming `AgnesForConditionalGeneration` is
  refused by name.

A passing test on the GPU machine shows a configuration runs and is correct; it is not a speed row. The full
validation (golden sets, serving, prefix cache, speculative decoding) runs on `main` on demand.

| | Qwen3.8-27B | Kolibri-1 | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|---|---|
| checkpoint | published (ours, int4 g64) | published (ours, int4 g64) | ours (int4 g64, not published) | published (ours, int4 g64) |
| `b70-serve` | yes | yes, two cards by default | the whole model on two cards (`--parallel auto` = tp), experts partly in pinned host memory | one card, `tp`, `pp`, `replica` (`--parallel auto` on two cards: `tp` at one request, `pp` above one) |
| `--parallel tp` | yes | refused | its default for the whole model: decode with MTP 1.0-1.25x pp's; prefill 0.69-0.81x pp's (32k / 128k-token prompt) | yes |
| `replica`, `--max-num-seqs` | yes | refused | up to 4 requests on `pp` or `tp` sharing a KV page pool (below); `replica` refused | up to 4 requests on one card, `pp` or `tp`; up to 8 under `replica` (4 a card) |
| `--parallel pp` (two cards) | yes | its default | yes, when asked: faster prefill | yes |
| `b70-decode` | yes | decode and prefill, two cards by default | decode and prefill, the whole model or `--layers N` | decode and prefill, no MTP |
| MTP head (`--spec mtp`; `--spec auto` = adaptive MTP) | yes | none (`auto` = off) | `b70-serve`: adaptive MTP by default, `--spec-max` 1 to 3; `b70-decode` decodes plain | as Qwen3.8-Flash-Next |
| `--spec dflash` | yes: one card (with prompt lookup inside), up to 4 requests per card, `replica`, `tp` or `pp`, bf16 or int8 KV; `b70-serve --spec auto` takes it when the drafter is downloaded | `b70-serve`: the DSpark drafter (below); `b70-decode` refuses | the DFlash 2 drafter on `pp` and `tp`; `--spec auto` takes it there when downloaded | the DFlash 2 drafter on one card, `replica`, `pp` and `tp`; `--spec auto` takes it on one card and `replica`, and with one request on `pp` and `tp` |
| `--kv-cache int8` | yes | refused | yes, `pp` and `tp`: decode and prefill within 2 % of bf16, 12.84 KiB a position | yes, in every mode |
| prefill backends | `l0` (default), `l0-int8` | `l0` only | `l0` (default), `l0-int8` opt-in (`pp` and `tp`) | `l0` (default), `l0-int8` opt-in |
| KV cache per position (bf16) | 64 KiB | 20 KiB (+ 335.5 MB of sliding-window rings) | 24.21 KiB (12 QSA layers: K + V 2 KiB + 18 B of indexer keys each) | 20.18 KiB (10 QSA layers) |
| `--max-len auto`, one card, int8 head | 146,944 with MTP (the default; the context is sized for 4096-row prompt chunks); about 190k with `--spec off` (computed) | 262,144 on two cards (split at layer 25) | not served whole on one card; see below | 262,144 |
| with `--kv-cache int8` | 262,144, with or without MTP | - | - | 524,288 |

## Qwen3.8-Flash-Next

Qwen's `Qwen3.8-Flash-Next` (`model_type qwen4_exp`) is a large MoE model:

- 48 layers: 36 gated delta-net layers with a sigmoid output gate, and 12 QSA (sparse-attention) layers that attend to
  the top 512 blocks of 4 positions plus the open block;
- a 512-expert, top-10 MoE in every layer;
- 4-stream hyper-connections in place of a single residual stream;
- a per-layer n-gram embedding (PLE) whose 51.8 GB int8 table lives in host memory and is read by the card directly.

Two checkpoints load. Our own g64 export (`tools/quantize/quantize_qwen4exp.sh`) is the one served whole. The engine
reads its n-gram table from `ple-int8/` only, so the download can leave out 96 GB of the bf16 table (files 4-23, kept in
the repo for other engines), about 133 GB in all:

```sh
hf download urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ \
  --exclude "model-0000[4-9]-*" --exclude "model-0001?-*" --exclude "model-0002[0-3]-*"
```

### Preparing a snapshot

Two files have to sit beside the weights before the engine will load Flash-Next.

1. The n-gram table in int8. Our model repo ships it as `ple-int8/` inside the snapshot. For another export, convert it
   once (about 51.8 GB next to the snapshot, so check free disk space first). The engine looks for
   `<snapshot>/ple-int8/`, then `<snapshot>-ple-int8/`, and if both are missing refuses with this command:

   ```sh
   python3 tools/quantize/qwen4exp/ple_int8.py <snapshot> <snapshot>-ple-int8/
   ```

2. The original model's tokenizer: `Qwen/Qwen3.8-Flash-Next`'s `tokenizer.json`, whose pre-tokenizer split adds
   `\p{M}`. It is read from the snapshot directory, and our export ships it. `b70-serve` refuses a snapshot whose
   `tokenizer.json` is Qwen3.8's (no `\p{M}`).

The stop ids come from the snapshot's `generation_config.json` (`<|im_end|>` and `<|endoftext|>`).

The first load of an n-gram table compares sampled rows with its files after reading them (about 28 s on a slow drive),
then writes a small record (the engine version and each file's path, size, modification time and inode) to
`~/.cache/b70/ple-checked-<hash>` (`$XDG_CACHE_HOME/b70/` when that is set). Later loads whose files match the record
skip the comparison; a re-download or a new file runs it again. The load line says whether it ran.

### Speed

Our export, two cards, at about 1-4k context:

| | `pp` | `tp` |
|---|---:|---:|
| prefill served (DFlash 2, cold), 32,768-token prompt | 6.13 s to the first token (5,342 t/s; 5.77 s, 5,681 t/s with `l0-int8`) | 5.61 s (5,840 t/s; 5.29 s, 6,198 t/s with `l0-int8`) |
| prefill served (DFlash 2, cold), 65,545-token prompt | 11.49 s (5,703 t/s) | 11.25 s (5,825 t/s; 10.64 s, 6,163 t/s with `l0-int8`) |
| the prompt pass alone (`b70-decode`), 32k-token prompt | 5,858 t/s (6,350 with `l0-int8`) | 6,571 t/s (6,865 with `l0-int8`) |
| the prompt pass alone (`b70-decode`), 128k-token prompt | 6,339 t/s (6,903 with `l0-int8`) | 5,434 t/s (5,815 with `l0-int8`) |
| first token, 38-61-token prompt (cold) | 0.23-0.31 s | 0.15-0.19 s |
| decode, MTP off (code / prose / tool calls) | 54-59 / 48-49 / 52-63 t/s | 59-66 / 49-55 / 54-70 t/s |
| decode, MTP (code / prose / tool calls) | - | 109 / 76 / 98-121 t/s |
| decode, DFlash 2 (code / prose / tool calls) | 154 / 90 / 105-177 t/s | 180 / 89 / 109-207 t/s |

`--max-len auto` gives 65,536. Passkey retrieval is 3 of 3 at 61,955 ids, and a prefix cache hit's output is identical
to the cold run.

### Memory: the expert tier

The whole model does not fit two B70s: its routed experts alone are 64.17 GB at int4 g64. So when the model is served
whole (no `--layers`):

- Each card keeps the most-routed experts its VRAM has room for after the rest of the plan, the same count in every
  layer.
- The kernels read the rest in place from pinned host memory: one range per layer, about 12.4 GB (beside the 51.8 GB
  n-gram table under `--n-gram-location ram`). A miss costs its bytes at about 11.2 GB/s on top of the VRAM time.
- Which experts are most routed comes from a routing profile made by `tools/oracle/offload_curve.py profile`. Our model
  repo ships it as `expert-profile.safetensors` inside the snapshot; for another export, put it beside the snapshot as
  `<snapshot>-expert-profile.safetensors`. The engine looks inside first, and the startup line names the file it
  read. Without one, experts are kept by id. Ours counts 42 routing traces of the export itself:
  the 36 tool-call conversations, an agentic transcript and 7.5 % prose (repository docs, a novel, the golden prose
  prompts). It gives a computed 81 % of expert reads served from VRAM on two cards at 32,768.
- `--max-len auto` takes the longest of 65,536, 131,072 and 262,144 whose projected decode speed stays within 1 % of
  65,536's, and never less than 65,536.
- The placement is static; experts are not swapped while serving.
- `--host-experts auto` (the default) computes the experts in host memory on the CPU wherever a startup measurement
  says that beats reading them over PCIe, per number of rows a step (1 for a plain step, 2-4 for a verify), and
  re-decides from the observed CPU time while serving. Under `tp` each card's halves go to the CPU, both cards' in one
  batch. `gpu` reads them over PCIe, `cpu` computes all of them on the CPU. The output is the same either way. The CPU
  is shared: a busy CPU slows decode.

With the n-gram table on the drive (`--n-gram-location ssd`, the default) the load pins 26.5 GB of host memory under
`tp` at 65,536 (the experts 24.4 GB, the embedding 1.3 GB, the table's scales and row cache 0.8 GB), and the planner
refuses a start with less than that plus 16 GiB (43.7 GB) of MemAvailable; the prefix cache then takes what is left
(`--prefix-cache-gb auto`), so the model needs at least 64 GB of system RAM. With `--n-gram-location ram` the load pins
77.5 GB and the server holds about 104 GB with the prefix cache, so it needs 128 GB. Run nothing else memory-hungry beside it: when RAM runs short the
kernel can move the server's host memory to swap, and the experts read from it then come back from disk.

### Truncated runs: `--layers`

`--layers N` loads the first N layers, then the final mixer and the head. It is a development mode. `--layers auto`
takes the planner's N for the cards and `--max-len`.

The prefill scratch is about 1.5 GB per card (the 512 MiB expert weight batch and score rows that grow with
`--max-len`). It is planned into `--layers auto` and `--max-len auto` when a run prefills.

Launch counts (computed): 779 per decode token at 48 layers, 75 at `--layers 4`. Prefill runs the prompt in chunks of
up to 2048 (`--prefill-chunk C`) on the `l0` backend: flash attention for positions that see at most 2051 others,
then the indexer's own block selection and a sparse flash attention past them. That is 358, 361 or 360 launches per
chunk at `--layers 4` (all dense, straddling position 2050, all sparse) and about 3,950 at 48 layers.

### Serving

`b70-serve <checkpoint>` serves the whole model on two cards, or with `--layers N` a truncated one on one card or two,
as OpenAI chat through the Qwen chat path. The template is Qwen3.8's (the original's newer revision adds
`{% generation %}` markers, which render nothing). Tool calls are XML and reasoning is `<think>`, as for Qwen3.8.
Sampling defaults are the checkpoint's `generation_config.json` (1.0 / 0.95 / 20); `"temperature": 0` is greedy.

The prefix cache keeps this family's state with each snapshot: 115.7 MB for the 36 GDN states and convolution rows,
the PLE history and the QSA open block's raw keys, plus 21 KB with the head. Each position takes 24,792 B in its blocks
(plus 2,066 with the head), in one layout on one card or two.

MTP in `b70-serve`:

- `--spec auto` (the default) and `--spec mtp --spec-max K` (K from 1 to 3) draft with the MTP head and verify K + 1
  rows in one list (790-795 launches at 48 layers, 86-91 at `--layers 4`, computed).
- The head uses vLLM's form, with `pre_fc_norm_hidden` as one RMSNorm over the 4 streams. Draft steps after the first
  reuse step 0's sparse-attention
  selection. Its bf16 experts are quantised to int4 g64 at load.
- On two cards it runs on the second and reads the first card's embedding over peer access.
- Each request picks its drafts one at a time. Every draft step ends with the head's probability for its token, and a
  greedy request keeps drafting, up to 3, only while that probability makes the next draft pay over the model's cost
  table (under `tp` each card's half of the vocabulary is summed on the host). Sampled requests pick their number of
  drafts, 0 to 3, from their own acceptance.
- In a verify of several rows each distinct expert is read once and applied to every row that chose it.
- Prompt lookup runs inside MTP on `pp`. A long copied run is checked 16 rows at a time (one verify costs about 3.6
  plain steps at 4k and at 32k context), a short one in the head's own 4-row list. A lookup verify is taken only
  where it expects more tokens a plain step than the head's own round would give, from each one's acceptance in
  this request and the server's measured costs. Prompts that edit or copy code run 1.24x faster than with 4-row
  lookup verifies (quoting 1.36-1.37x, re-emitting 1.42-1.43x, renaming 0.95-1.02x); tool calls 1.00x, prose 1.00x,
  code 1.04x, every output identical.
- `--spec dflash` drafts with the DFlash 2 drafter instead of the head, on one card, `pp` or `tp` (with `--max-num-seqs`
  each request drafts with its own drafter session: its ring and taps, 43 MB a request):
  `urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound` (our int4 export, 0.5 GB) from the HF cache, else
  `incoai/Qwen3.8-Flash-Next-DFlash2` (int8 at load), unless `--draft-model` names one. One drafter pass (about 2 ms)
  drafts 7 tokens; a round checks as many of them as give the most tokens for the time, from each draft's own
  probability and the server's measured costs - 1 to 3 in the 4-row lists, 4 to 7 in 8-row lists built the way the
  16-row lookup list is (5 to 8 rows cost 1.4-1.9 plain steps at 4k context). The drafter reads the average of the four
  hidden streams after layers 5, 15, 25, 35 and 45, and a 2-bit copy of the int8 head picks 64 candidates a row for
  it. It lives on the last card with 0.8 GB of weights and buffers (fewer experts fit there). Served on `pp` against
  the head: code 1.04x, prose 1.06x, tool calls 1.01x, every output the same text, so `--spec auto` takes the drafter
  on `pp` with one request. Under `tp` the drafter runs whole on the second card beside a copy of the whole int8 head
  (0.64 GB more there) and checks up to 7 drafts as on `pp`, 4 to 7 in 8-row lists built the way the 16-row lookup
  list is (5 to 8 rows cost 1.2-1.6 plain steps at 4k context). Against the drafter at 3 drafts a round: tool calls
  1.17x, prose 1.07x; against the head: tool calls 1.18x, prose 0.99x. The 8-row lists add up their rows in another
  order than a plain step, so some outputs take the other side of a near tie (code from its 29th token); `--spec
  auto` takes the drafter under `tp` as on `pp`.
- Under `tp` prompt lookup runs inside MTP too, with the same 16-row list on both cards. There the head's own 4-row
  verify costs about 1.6 plain steps and the 16-row one about 3.8 (58 ms against a 15.2 ms plain step at 4k
  context, 3.7 at 32k), and the same rule picks between them. Prompts that edit or copy code run 1.21x faster than
  with 4-row lookup verifies (re-emitting 1.45-1.51x, quoting 1.12x, renaming 0.98-1.07x); tool calls 1.00x, code
  1.00x, prose 1.05x, every output identical but one 32k quoting prompt, which writes another text from its 14th
  token.

### Four cards: two pairs behind one server

With four B70s visible, `--parallel replica-tp` and `--parallel replica-pp` run the model on two pairs of cards, each
pair `tp` or `pp` as on two cards, and split the requests over the pairs (`--max-num-seqs N` up to twice what one pair
takes, rounded up for the first pair). Each pair has its own KV page pool and its own drafter; the second pair's load
reuses the first's host tables (the n-gram table, the embedding, the experts' host mirrors) and CPU expert pool, so host
memory holds one copy of the model. A lone request runs on the first pair and leaves the second idle.

```
# Qwen4-35B-A3B and Qwen3.8-Flash-Next: two pp pairs (what --parallel auto picks from --max-num-seqs 2 up on four cards)
./build/src/cli/b70-serve $Q4 --parallel replica-pp --max-num-seqs 8
# the same with every layer split over each pair; Qwen3.8-27B and Inkling 2 Mini take only this form
./build/src/cli/b70-serve $Q4 --parallel replica-tp --max-num-seqs 8
```

The gate picks the pairs from the cards' peer access and a bandwidth probe (the three ways to split four cards into two
pairs; the pair with the better of its slower direction wins, canonical order within 2 %), and prints the pairing. With
three visible cards it uses the best pair and says so; with more than four it refuses and names `ZE_AFFINITY_MASK`.
`--parallel tp` across four cards is refused (use `replica-tp`). Kolibri-1 serves one request at a time and has no pair
mode. Two pairs of cards have been checked on a two-card machine only, as two pairs on the same two cards one request
at a time (tests `same_cards_replica_tp_test`, `same_cards_replica_q4_test`, `qwen4exp_shared_host_test`): two pairs
running at once on the same two cards cannot be compared there, because their crossing kernels wait for partners on the
other pair's busy card.

### Several requests at once: `--max-num-seqs N`

`--max-num-seqs 2` to `4` serves several requests at once on `pp` or `tp` (one card does not hold the model). The
requests share one KV cache the size of one request's context, kept in pages: any request grows into the free pages,
and a request that finds none left ends with `length`. Each request keeps its own recurrent state, scratch and MTP
drafts, or its own DFlash 2 drafter session (43 MB a request); `--spec auto` takes the drafter here as with one
request. While a request slot is idle its own buffers hold experts in VRAM, and a request that starts takes them back,
zeroed.

A request alone on such a server runs at nearly its `--max-num-seqs 1` speed. One request on a `--max-num-seqs 4`
server against a `--max-num-seqs 1` server, golden and tool-call sets, 256 tokens, same text:

| | `tp` tool calls | `pp` tool calls |
|---|---:|---:|
| DFlash 2 | x0.97 | x1.00 |
| MTP | x0.98 | x0.94 |

Several requests are not faster in total: the experts that do not fit the cards are read on the CPU or over PCIe for
each request, and the requests share few of them. Use it when a second session must not wait for the first to finish.

```sh
./build/src/cli/b70-serve $O --max-num-seqs 4     # up to four requests at once
```

### `pp` or `tp`

Two cards split the model one of two ways:

- `--parallel pp` gives each card half of the layers: 24 each, with the MTP head and the lm_head on the second.
- `--parallel tp` (what `b70-serve`'s `--parallel auto` picks for the whole model on two cards; one card when only one
  is visible) gives each card half of every layer: half the attention and gated delta-net heads, half of every
  expert (each card keeps its own experts' halves resident and reads the rest from host memory), and half the
  lm_head's vocabulary. The MTP head is whole on the second card. The two halves are summed after each mixer and each
  MoE block by peer writes.

Decode with MTP is as fast or faster under `tp` (code 1.25x `pp`'s, prose 1.01x, tool calls 1.01x). Prefill is slower: 0.69x `pp`'s for a
32k-token prompt and 0.81x for 128k. Both cards still run their own hyper-connections and part of the indexer's block
scoring (the scoring itself is split across the cards). `tp` needs `--layers N` rather than `--layers auto`, and has no
`--pipeline-split` (the lm_head is int8 in both binaries)

```sh
# every command below needs the PLE int8 file beside the snapshot (<snapshot>-ple-int8/)
O=<our export>   # the whole model; experts that do not fit VRAM in pinned host memory (63.2 GB pinned with the PLE)
./build/src/cli/b70-serve $O                     # two cards: tp
./build/src/cli/b70-serve $O --parallel pp        # faster prefill, slower decode
./build/src/cli/b70-serve $O --parallel pp --kv-cache int8 --max-len 131072   # twice the context in the same memory
./build/src/cli/b70-decode $O --parallel pp --bench --depth 4096 --tg 256
./build/src/cli/b70-decode $O --parallel tp --bench --prefill-length 4096 --tg 32
./build/src/cli/b70-decode $O --parallel tp --bench --prefill-length 2048,8192,32768,65536 --tg 64 --max-len 65792
#   every length on one load, each from the loaded state (a load is ~2.5-3 min)

# truncated (development mode)
./build/src/cli/b70-decode $O --layers 18 --ids tests/golden/prompts/q4exp_short.ids --n 32
./build/src/cli/b70-decode $O --layers 38 --parallel pp --bench --depth 4096 --tg 256
./build/src/cli/b70-decode $O --layers auto --max-len auto --ids tests/golden/prompts/q4exp_short.ids --n 8
# the prompt prefilled in chunks (l0 only), then decode; and the prefill bench row
./build/src/cli/b70-decode $O --layers 18 --ids tests/golden/prompts/q4exp_4k.ids --n 32 --prefill
./build/src/cli/b70-decode $O --layers 37 --parallel pp --bench --prefill-length 32768 --tg 16 --max-len 33024

# served truncated, MTP K = 2, one card / two
./build/src/cli/b70-serve $O --layers 18 --spec mtp --spec-max 2
ZE_AFFINITY_MASK=0,1 ./build/src/cli/b70-serve $O --layers 37 --parallel pp --spec mtp --spec-max 2
```

### Prefill on two cards

- Prefill runs on `l0` by default. `--prefill-backend l0-int8` is opt-in, under `pp` and `tp`: the four int4 dense
  linears (GDN qkv||z and out_proj, attention q||gate||k||v and o_proj) run on the rotated int8 walk (K 2560
  zero-padded to three 1024-wide Hadamard blocks); the experts, hyper-connections, PLE and indexer stay bf16. It is
  lossy (against `l0` the last logits' cosine about 0.993 on 18 layers) and measured 0.5-1.4 % faster, since most of
  this model's prompt time is in the experts and hyper-connections. It runs beside `--kv-cache int8`. Under `pp` the prompt runs in 4096-row chunks
  (4k prompts 4.7 % faster than in 2048-row chunks, decode after them as fast); `tp` keeps 2048-row chunks (a 4k
  prompt in one 4096-row chunk has nothing to overlap with). `--prefill-chunk` is at most 4096.
- Under `pp` each chunk crosses between the cards by copy, with card 0 running the next chunk while card 1 finishes
  this one. Under `tp` two chunks are in flight, each one's sums crossing on the copy engine beside the other's
  compute.
- Each layer's experts that live in host memory are copied onto the card on the copy engine while the layers before
  it compute. A short chunk (under 1,280 rows under `pp`, any chunk that runs alone under `tp`) reads them in place
  instead.
- Between prefills the idle prefill scratch is lent to the expert cache, so decode keeps more experts resident. A
  prompt under 1,280 tokens does not use the copy buffers, so the most-routed of the lent experts (about 200 a card,
  in those buffers) stay resident through it.

### Limits

- Four requests at once at most, on `pp` or `tp` (`--max-num-seqs 4`), further requests wait their turn.
- At least 64 GB of system RAM and the model on a fast NVMe (128 GB with `--n-gram-location ram`).
- MTP in `b70-serve` only: `b70-decode --spec mtp` is refused.
- `--kv-cache int8` (opt-in) stores the 12 sparse-attention layers' K and V rotated in int8 with one fp16 scale a head
  and position: 13,152 B a position against 25,344 B (the indexer keys stay as they are). Measured served with MTP,
  both modes: generation and prefill within 2 % of bf16, the most likely next token the same as the fp32 reference's
  at every judged position. `--max-len auto` picks 65,536 with either cache; on `pp`, `--max-len 131072 --kv-cache
  int8` fits and decodes as fast as bf16 at 65,536.
- `reasoning_effort` is not forwarded to the template, as for Qwen3.8.
- No `--profile`. Context is capped at the trained 262,144.

Variables for tests and timing only:

| variable | values | what it does |
|---|---|---|
| `B70_Q4_TIE_TOL`, `B70_Q4_SEL_TOL` | a float | the golden test's routing and selection near-tie tolerances (1e-3 proposed) |
| `B70_Q4_RESIDENT` | `all` \| `none` \| `random:<f>:<seed>` \| `adversarial` | a test placement of the routed experts, at any layer count |

## Qwen4-35B-A3B

Qwen4-35B-A3B (`model_type qwen4_moe`) is Qwen3.8-Flash-Next's design at a smaller width:

- 40 layers: 30 gated delta-net layers and 10 QSA (sparse-attention) layers whose indexer picks the blocks each token
  attends to;
- 256 experts of width 512 in every layer, 8 routed per token;
- 4-stream hyper-connections in place of a single residual stream, their mixers in int8;
- a per-layer n-gram embedding (PLE) table, an MTP head, and a DFlash 2 drafter.

It runs from our int4 g64 export. The download is about 41 GB with the n-gram table; the drafter is a second
repository:

```sh
hf download urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
hf download urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound   # the DFlash 2 drafter, our int4 export
```

The n-gram table is read as for Qwen3.8-Flash-Next: `--n-gram-location ssd` (the default) leaves its rows in the
model's `ple-int8/` folder and reads the ones each step needs from the drive, so the model's drive should be a fast
NVMe; `ram` pins the table in host memory. `--weights-cache DIR` keeps the repacked weights in `DIR` as for Flash-Next.
`--max-len auto` keeps every routed expert on the cards. The chat format is the release's own: tool calls, reasoning, and
`reasoning_effort` per request (`xhigh`, `high` the default, `low` or `off`; `medium` is refused). Earlier turns'
reasoning stays in the prompt unless `chat_template_kwargs.preserve_thinking` is false.

```sh
Q4=urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ
# one card: the DFlash 2 drafter once it is downloaded (else the MTP head), 262,144 positions
./build/src/cli/b70-serve $Q4 --parallel 1 --prefix-split-last
# the int8 KV cache: 524,288 positions on one card
./build/src/cli/b70-serve $Q4 --parallel 1 --kv-cache int8 --prefix-split-last
# two cards, one session: every layer split over both (what `--parallel auto` picks), up to 1,048,576 positions
./build/src/cli/b70-serve $Q4 --parallel tp --kv-cache int8
# two cards, the layers split: the same 1,048,576 positions
./build/src/cli/b70-serve $Q4 --parallel pp --kv-cache int8
# two cards, a model copy each: up to 8 requests, 4 a card
./build/src/cli/b70-serve $Q4 --parallel replica --max-num-seqs 8
# one card, 4 requests sharing the card's KV page pool
./build/src/cli/b70-serve $Q4 --parallel 1 --max-num-seqs 4
# the faster prompt pass (opt-in)
./build/src/cli/b70-serve $Q4 --parallel 1 --prefill-backend l0-int8
```

### Modes

| `--parallel` | requests (`--max-num-seqs`) | context at `--max-len auto` |
|---|---|---|
| `1` | 1 to 4, sharing the card's KV page pool | 262,144 (bf16 cache), 524,288 (`--kv-cache int8`) |
| `tp` (`auto` on two cards at one request) | 1, or 2 to 4 | up to the trained 1,048,576 |
| `pp` (`auto` on two cards above one request) | 1, or 2 to 4: each card runs one request's half of the layers while the other runs another's | up to the trained 1,048,576 |
| `replica` | 2 to 8: a model copy a card, each with its own pool and engine | as one card |

With `--max-num-seqs` above 1 on one card, name `--parallel 1`. The prefix cache works in every mode, to the full
1,048,576 positions; a `tp` prefix-cache hit answers as the cold run does.

### Speculative decoding

`--spec auto` takes the DFlash 2 drafter when it is in the Hugging Face cache, and the MTP head otherwise (the startup
line says which): in every mode, also with several requests (up to 4 on one card, 8 on two cards under `pp`, `tp` or
`replica`). Past 4 requests on `pp` and `tp` a step drafts and verifies in two groups of up to 4 requests, a batched
draft and a 16-row verify each. The drafter drafts up to 7
ids a round (`--spec-max` 1 to 7; MTP 1 to 3); `tp` checks up to 7 drafts too. Several requests on one card or
`replica` share one batched draft and one 16-row verify a step: 8 rows each at 2 requests, 4 each at 3 or 4.

The drafter's served speed against MTP on the same server and text (golden code, prose and tool-call sets; the figures
and their sources are in [benchmarks.md](benchmarks.md#qwen4-35b-a3b)): one request on `pp` code x1.53, prose x1.01, tool
calls x1.04; on `replica` (one request a card) code x1.71, prose x1.03, tool calls x1.02; on `tp` code x1.98, prose
x0.97, tool calls x1.16. On one card with 2 requests: code x1.85, prose x1.17, tool calls x0.99; with 4: code x1.36,
prose x1.11, tool calls x1.03. The golden code answers repeat their programs, which favours the drafter; tool calls
are the plainer measure.

### Speed and memory

Served, one request, greedy (`code / prose / tool calls`, the DFlash 2 drafter):

| | prefill | decode, t/s |
|---|---:|---|
| one card | 7,889 t/s (32k prompt) | 289 / 179 / 191 |
| two cards `tp` | 9,898 t/s (32k prompt) | 303 / 179 / 206 |
| two cards `replica`, 2 requests (total) | 12,967 t/s (4k prompt) | 579 / 355 / 359 |

`--prefill-backend l0-int8` is opt-in (the four int4 dense linears on the int8 walk): one card 8,050 t/s at 32k. It
runs beside `--kv-cache int8`. Four requests sent together on one card write 1.12x the total of the same four one at a
time. With MTP off, one card decodes 144 t/s at a 4k prompt, 132 t/s after 128k (bf16 cache) and 125 t/s after 512k
(`--kv-cache int8`); two cards `tp` with `--kv-cache int8` find a passkey in a 1,039,547-token prompt, reading it at
5,980 t/s. At 262,144 positions the card holds 28.3 of its 32.5 GB, the model 19.5 GB of it. More rows, and how they
were measured: [benchmarks.md](benchmarks.md#qwen4-35b-a3b).

### Limits

- Up to 4 requests on one card, `pp` or `tp`; up to 8 under `replica` (4 a card).
- `b70-decode` runs the model without MTP (`--spec mtp` is refused there); the MTP head and the drafter are
  `b70-serve`'s.
- The model's own n-gram table needs a fast drive under `--n-gram-location ssd`, or host memory for the table under
  `ram`.

## Inkling 2 Mini

Thinking Machines' Inkling 2 Mini (`model_type inkling2_loop`, Apache-2.0) is a looped MoE model:

- 24 layers run as 48 visits: layers 6-17 run three times, the later passes steered by loop controllers;
- 20 sliding-window layers (1,024 keys) and 4 full-attention layers without RoPE (a relative bias, short convolutions
  on K and V, per-token sinks, a gate) - the full layers are visited 8 times, so they hold 32 KiB of cache a position;
- 128 experts, top 8, hidden size 2304, about 3.4 B parameters active a token;
- its own speculative drafter (DSpark: three draft layers and a recurrent Markov head), shipped as `mtp.safetensors`.

It runs from the release itself: the experts in their own NVFP4 / MXFP8 codes, decoded exactly in the kernels; the
attention, gate and output projections int8 at load. Images and audio are refused (no encoder is loaded).

```sh
I=thinkingmachines/Inkling-2-Mini
hf download $I                 # 20.2 GB, the drafter included

# one card: the drafter on (it ships in the checkpoint), prompt lookup inside it, the prefix cache across turns
./build/src/cli/b70-serve $I
# two sessions at once on two cards (replica: a full copy a card, each with its drafter)
./build/src/cli/b70-serve $I --max-num-seqs 2
# the int8 cache for the full-attention visits: about 1.8x the context
./build/src/cli/b70-serve $I --kv-cache int8
# one session on two cards: the model split between them, 1,048,576 positions with the int8 cache
./build/src/cli/b70-serve $I --parallel pp --kv-cache int8
# one faster session on two cards: every visit's heads and experts split between them
./build/src/cli/b70-serve $I --parallel tp

./build/src/cli/b70-decode $I --plan
./build/src/cli/b70-decode $I --ids prompt.ids --n 256 --prefill
./build/src/cli/b70-decode $I --profile --depth 4096
```

What it supports:

- `--spec auto` (the default) runs the drafter with a K each request's acceptance picks, up to `--spec-max` (1 to 7);
  `--spec off` decodes one id a step. Greedy output is the drafter-off output where no verify width flips a near-tie.
- The reasoning effort is the request's `reasoning_effort` (or `chat_template_kwargs.reasoning_effort`): `none`,
  `minimal`, `low`, `medium`, `high` (the default, 0.9), `xhigh`, `max`, or a number from 0 to 0.99. The model has no
  hard "thinking off": `none` (or `enable_thinking: false`) is effort 0, and at effort 0 it still opens most answers
  with a reasoning block (hundreds of ids before code). Its reasoning comes back as `reasoning_content` and its ids are counted in
  `usage.completion_tokens_details.reasoning_tokens`; its tool calls come back as OpenAI tool calls (several a turn).
- `--parallel 1`, `replica`, `pp` and `tp`. `--max-num-seqs N` runs several requests at once (below): up to 4 on one
  card, 8 under `replica` (4 a card) and under `tp` 4 with the drafter, 8 without it (`--spec auto` above 4 decodes
  plain); `pp` serves one.
- `--parallel replica` (`--max-num-seqs 2` on two cards): a full engine a card, each with its drafter and prompt lookup
  inside it; each request's ids are the one-card server's.
- `--parallel pp` runs visits 0-23 on card 0 and 24-47 on card 1, the drafter beside the head on card 1; its output
  is one card's, bit for bit. It holds 685,312 positions with the drafter in bf16 and the trained 1,048,576 with
  `--kv-cache int8`. A long prompt runs on both cards at once (two chunks in flight): about 1.6x one card at 16k and
  1.7x at 32k; decoding is one card's step plus about 0.3 ms. `--parallel auto` picks `pp` when the asked
  `--max-len` does not fit one card. With the int8 cache a passkey at 10, 50 or 90 % of a 1,039,565-id prompt is
  answered; that prompt reads at 762 t/s (23 minutes) and decoding runs at 15.1 t/s (128k: 3,710 and 47.2 t/s).
  Served with the prefix cache on, a cold 32,768-id prompt reads at 7,641 t/s with `--prefill-backend l0-int8` and
  the int8 cache (the prompt pass alone 7,923): the snapshots at its block ends are copied out beside the next chunks.
- `--parallel tp` gives each card half of every visit's heads (12 q / 4 kv) and half of every expert's width (576 of
  1,152 columns), and the drafter's three layers split the same way; the walk's mixes, controllers and norms, the head
  and the drafter's Markov head run whole on both cards, and two all-reduces a visit (96 a token, six more a draft
  pass) add the cards' halves. Its output is judged against the f32 reference (the halves' sums are added in another
  order than one card's), and both cards' ids are checked equal every step. It holds the trained 1,048,576 positions
  with the drafter, in bf16 and with `--kv-cache int8`. Decoding is 1.16x one card
  (4k, drafter off) and 1.2-1.5x served with the drafter (code, prose, tool calls); a 4k prompt reads 1.25x one
  card's and a little ahead of `pp`, but from 16k `pp` is faster (16k: 7,100 against 7,892 t/s): the walk's glue runs
  whole on both cards under `tp`.
- `--kv-cache int8` is opt-in, and so is the int8 prompt pass, `--prefill-backend l0-int8` (it runs on the int8 cache).
- The prefix cache keeps each snapshot's window rows (the last 1,023 positions of the 40 window visits), the
  convolution histories and the drafter's state: about 188 MB, plus the full visits' cache, 36 KiB a position (bf16)
  or 20.25 KiB (int8). A restore continues bitwise.
- `--max-len auto`: 262,144 positions on one card with the drafter (bf16 cache).

Several requests at once (`--max-num-seqs N`): the requests share the full-attention visits' cache in pages of 2,048
positions (any one may use all of it); each has its own window rows, convolution histories and drafter state. Each
request's steps are its own until two or more decode: then their rows run in one step (each request's anchor and
drafts) of up to 8 rows for two requests and up to 16 from three (four requests on one card, DFlash 2: 114.0 -> 125.4
t/s in all, the golden and tool-call sets four at a time), and with the DFlash 2 drafter (packed int4) one card drafts up to four requests in one pass; under
`tp` each request drafts with its own pass. DSpark (`--spec mtp`) serves one request, so `--spec auto` with several
takes DFlash 2 when it is downloaded and decodes plain otherwise (the log says how to get it). A request alone decodes
as with `--max-num-seqs 1`. A long prompt reads in chunks of 4,096 ids with one step of the decoding requests between
chunks, so they slow while it reads: under `tp`, three short requests beside a 131,072-id prompt answered 64 ids in
about 34 s, the long prompt's own time.

| `--max-num-seqs` | where | the pool (DFlash 2) |
|---|---|---|
| 4, one card | one model copy | 114 pages (233,472 positions, bf16 cache) or 224 (458,752, `--kv-cache int8`) |
| 8, `replica` | a copy a card, 4 requests each | a pool a card, as one card's |
| 4, `--parallel tp` | one copy split over both cards | 842 pages (1,724,416 positions, `--kv-cache int8`); one request up to 1,048,576 |

```sh
./build/src/cli/b70-serve $I --max-num-seqs 4 --kv-cache int8                  # one card, 4 requests
./build/src/cli/b70-serve $I --max-num-seqs 8 --kv-cache int8                  # replica, 8 requests
./build/src/cli/b70-serve $I --parallel tp --max-num-seqs 4 --kv-cache int8    # tp, 4 requests, 1M one request
```

### Speed and memory

| | one card | two cards `tp` |
|---|---:|---:|
| prefill, 4k prompt (`b70-decode`, `l0-int8`) | 4,932 t/s | 6,173 t/s |
| prefill, 32k prompt (`b70-decode`, `l0-int8`) | 3,939 t/s | 5,794 t/s |
| prefill, 64k prompt (`b70-decode`, `l0-int8`) | 3,137 t/s | 4,801 t/s |
| decode at 4k (`b70-decode`, drafter off) | 69.5 t/s | 80.6 t/s |
| decode with the drafter, served: code / prose at ~4k ids | 100.5 / 157.9 t/s | 134.4 / 203.3 t/s |
| the same at ~32k ids | 94.5 / 120.7 t/s | 180.1 / 144.9 t/s |
| the same, 36 tool calls (geometric mean) | 131.2 t/s | 161.3 t/s |
| two cards `replica`, 2 requests at once (golden + 36 tool calls, total) | 84.4 t/s |
| first id of a 200-id follow-up turn at 32k (a prefix cache hit), served | 0.27 s (restore 16 ms + prefill 230 ms) |
| a recorded 21-turn coding session (13k-107k prompts): time to first ids, the prefix cache on / off | 58.5 / 400.6 s |
| load | 22-26 s (28.7 s from a cold page cache) |

The two columns' decode and served rows are one build's, side by side (one request at a time, the prefix cache on);
`pp` reads a 64k prompt at 5,842 t/s.

The drafter pays where the text is predictable: at 4k on one card a verify of 2 rows costs 1.14 plain steps and one
of 8 rows 1.99 (the drafter's pass 0.28), so the server drafts only while a request's acceptance pays for it and falls
back to one id a step otherwise. The drafter's pass grows with the context (its full-attention layer reads every
position): 0.41 plain steps at 128k on one card, 0.43 at 128k and 0.59 at 512k under `pp`; the server's K reads the
measured costs at the request's depth. Weights are 17.8 GB on the card, the drafter 1.9 GB.

## Kolibri-1

Aleph Alpha's Kolibri-1 (`model_type kolibri1`) is an MoE model:

- 50 MoE layers: 384 experts, top 6, plus an ungated shared expert;
- hidden size 2560, 48 query and 4 KV heads of 128;
- 40 sliding-window layers (513 keys, with RoPE) and 10 full layers without position encoding (NoPE);
- sandwich norms, a 128,000-id vocabulary and a trained context of 262,144.

Our int4 checkpoint is `urakozz/Kolibri-1-W4A16-g64-AutoRound-GPTQ` (AutoRound g64 symmetric, every routed and shared
expert in int4; the engine reads the shared expert as one more int4 block). `tools/quantize/kolibri/make_synth.py`
makes a small synthetic checkpoint in the same form.

Decode, prefill and serving are built; there is no speed row. At int4 the model holds about 42.5 GB of weights, so it
runs on two cards by default (`--parallel auto`). `--parallel 1` is refused unless the model fits one card: a
synthetic checkpoint, or `--layers N` (the first N layers only; 30 layers are about 26 GB).

Expected figures (computed): 756 launches per token and about 2.39 GB read per
token with int4 attention and the int8 head, a bandwidth ceiling near 250 t/s on two cards.

Prefill (`--prefill`, `--prefill-length N`) runs chunks of up to 2048 positions on the `l0` backend: 2252 launches per
chunk plus 5 for the head, with about 0.9 GB of prefill scratch per card. Each layer takes 45 launches: the attention
linears as bf16 slabs plus `pf_gemm`, windowed flash attention over the 4096-slot ring, and the 384 experts sorted and
dequantised to bf16 in 512 MiB weight batches for the grouped GEMMs. On two cards each chunk crosses once, by copy,
and the cards take turns; they do not overlap.

```sh
K=urakozz/Kolibri-1-W4A16-g64-AutoRound-GPTQ

# every command below needs two cards unless it says otherwise
./build/src/cli/b70-decode $K --ids k.ids --n 32                                  # split by bytes
./build/src/cli/b70-decode $K --ids k.ids --n 32 --pipeline-split 25
./build/src/cli/b70-decode $K --bench --depth 4096 --tg 256 --max-len 40960
./build/src/cli/b70-decode $K --parallel 1 --layers 30 --ids k.ids --n 8          # one card, 30 layers
./build/src/cli/b70-decode $K --ids k.ids --n 32 --prefill                        # prefilled
./build/src/cli/b70-decode $K --bench --prefill-length 32768 --tg 16 --max-len 40960   # the prefill bench row
./build/src/cli/b70-decode $K --ids k.ids --n 32 --prefill --prefill-chunk 1000
```

### Serving Kolibri-1

`b70-serve` runs the same engine behind the OpenAI server, on two cards by default.

- Template: Kolibri's ChatML template, the string in the checkpoint's `tokenizer_config.json`, byte-identical to
  transformers' `apply_chat_template` on 16 test cases.
- Tokenizer: its 128k tokenizer (127,998 ids; the head's last two rows have no token and are never emitted).
- Reasoning: the model opens its reasoning with `<think>`, which comes back as `reasoning_content`. The
  `chat_template_kwargs` `reasoning_effort` (`none` turns thinking off; `minimal`, `low`, `medium`, `high` (the
  default), `xhigh`, `max`) and `enable_thinking: false` reach the template.
- Tool calls: hermes JSON inside `<tool_call>`, returned as OpenAI tool calls (`finish_reason` `tool_calls`). A call
  that does not parse comes back as content.
- Sampling: a request without `temperature`, `top_p` or `top_k` samples with the checkpoint's
  `generation_config.json` values (1.0 / 0.97 / 128). `"temperature": 0` is greedy.
- Prefix cache: each snapshot carries the 40 sliding-window rings' last 512 positions (41.9 MB) beside the full
  layers' KV cache (20 KiB per position). `--max-len auto` reaches 262,144 on two cards.

```sh
# every command below needs two cards
./build/src/cli/b70-serve $K                                    # --max-len auto (262,144), int8 head
./build/src/cli/b70-serve $K --max-len 131072
./build/src/cli/b70-serve $K --prefix-split-last                # agentic sessions
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":
  [{"role": "user", "content": "Wie spät ist es in Berlin?"}], "chat_template_kwargs": {"reasoning_effort": "low"}}'
```

Checks: a passkey run (passkey 3 of 3 at 262,144 on two cards), and the German tool-call set
`tests/golden/toolcall-kolibri-de` (run `tools/toolcall/engine_generate.sh`, then `score.py --format hermes` against
the bf16 source's reference made by `oracle_generate.py --model kolibri`).

Limits, for `b70-decode` and `b70-serve` alike:

- Prefill on `--prefill-backend l0` only: `l0-int8` is refused, because its int8 linears rotate in 1024-wide Hadamard
  blocks and the hidden size is 2560. `--prefill-chunk` is at most 2048.
- No MTP head, so no `--spec mtp` or `lookup`, and `--spec auto` means off. `--spec dflash` is the DSpark drafter
  below.
- `--kv-cache int8` is refused (bf16 only). No `--profile`. Context is capped at the trained 262,144.
- The bench prompt is the first 42 ids of `de_prose.txt` through Kolibri's tokenizer.

Variables: `B70_KOL_TIE_TOL` (the golden test).

### Kolibri-1 with the DSpark draft model

This is built but has not yet run on the cards. `b70-serve` serves Kolibri-1 with speculative decoding from the
community DSpark drafter `intuit/Kolibri-1-dspark` (5 layers, hidden size 2560, 826 MB in bf16). The drafter reads
Kolibri's residual stream at the outputs of layers 3, 13, 23, 33 and 43 and drafts a block of up to 7 ids in one
pass. Kolibri checks them in one step of up to 8 rows. Greedy output is plain decoding's, token for token, and a
sampled request keeps the model's own distribution.

It plays the role DFlash plays for Qwen3.8, with three differences:

- each block row predicts the next position (the first draft comes from the anchor's own row);
- the block's attention is causal;
- a small Markov head (rank 256) corrects each row's candidates using the id chosen just before.

The drafter's `config.json` selects all of this; there is no extra flag.

```sh
K=urakozz/Kolibri-1-W4A16-g64-AutoRound-GPTQ
D=intuit/Kolibri-1-dspark                                  # fetch it into the HF cache first

# both need two cards
./build/src/cli/b70-serve $K --spec dflash --draft-model $D                 # drafts per step from acceptance, up to 7
./build/src/cli/b70-serve $K --spec dflash --draft-model $D --spec-max 4
```

It costs the drafter (bf16, about 1 GB with its buffers) and a copy of Kolibri's embedding (655 MB) on the second
card, plus verify scratch on both; `--max-len auto` takes them out of the context it gives. After each request the
log's `dspark:` line gives the accepted drafts and the tokens per verify. The model card reports about 3 tokens per
verify on chat and about 4 on maths, on vLLM.

Limits: `b70-serve` only (`b70-decode` decodes Kolibri plainly); `--spec mtp` is
refused; the drafter runs
in bf16. The speed is unmeasured: the cost table that picks the number of drafts is computed from the bytes a step
reads, and each verified row reads its own six experts per layer, so deep blocks cost more than on a dense model.

#### What to check on the first card run

The card tests are `ctest -R 'kolibri_verify|kolibri_dspark'`: the verify lists against the plain decode list
(synthetic and real model), and the real model with the drafter (greedy equals plain, tokens per verify, a seeded
sampled request). The code marks what to check with `TODO(card)`:

1. The load copies Kolibri's 655 MB embedding from card 0 to card 1 for the drafter (`cli/kolibri_spec.h`). If the
   first run stalls at load, look there first, and upload the copy from the host instead.
2. The cost table that picks the number of drafts (`MtpCost::kolibri_dspark`) is computed from bytes; measure the
   verify at M = 1 to 8 and the draft pass.
3. `kol_attn_decode` spills a few registers at M = 3 and 4 (ocloc warns); time the two halves of a deep verify's
   attention.
4. Each verify row reads its own six experts per layer; price that, then decide whether to read each distinct expert
   once.
5. The taps are the outputs of layers 3, 13, 23, 33 and 43 (the drafter's layer ids minus one, vLLM's rule); a low
   acceptance points here first.
6. The Markov walk looks at the head's top 16 per row, not the whole vocabulary; measure the acceptance gap.
7. The prompt's last 2048 positions reach the drafter 8 rows per replay (256 replays); time it.
8. `kolibri_dspark_test`'s bar (1.2 tokens per verify) is a placeholder; set it from the run.
