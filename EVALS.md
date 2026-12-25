# Evals: ISTA GSQ-RCO IQ2_XXS (this repack) vs unsloth UD-IQ1_M vs the full-precision API

Two upstream-format quants of DeepSeek-V4.1-Flash-1017 in the same size class (~138 vs ~140 GB resident), run
under identical conditions, plus DeepSeek's hosted API as the full-precision reference.

## Full-precision reference (DeepSeek API)

The same questions, prompts and settings (temp 0, thinking off) sent to DeepSeek's hosted API, model
`deepseek-flash`, which reports itself as "DeepSeek-V4.1-Flash" (2026-10-27).

| | ISTA GSQ-RCO (this) | unsloth UD-IQ1_M | **DeepSeek API (full precision)** |
|---|---|---|---|
| GSM8K (250) | 243 (97.2%) | 241 (96.4%) | 242 (96.8%) |
| MMLU (500) | 422 (84.4%) | 423 (84.6%) | **435 (87.0%)** |

- **Math survived 2-bit compression intact.** On GSM8K both quants match the full model (p = 1.0 for each).
- **Knowledge recall lost ~2.5 points.** On MMLU the full model beats both quants: it alone got 23 questions right vs
  ISTA's 10 (p = 0.035), and 21 vs unsloth's 9 (p = 0.043). Both quants lose about the same amount, which fits
  unsloth's lower perplexity not turning into better task scores.
- **Caveats:** the API doesn't confirm it serves exactly the `-1017` release, and hosted serving may differ from a
  local run in ways we can't see. On the first API pass, 4 GSM8K questions came back as empty replies. They were
  re-asked and all 4 answered correctly. The harness now retries empty replies, and those rows are marked in
  `evals/results/deepseek-api-flash.jsonl`. The API can't score perplexity: it returns probabilities only for text
  it generates.

## Quant vs quant

| | **ISTA GSQ-RCO IQ2_XXS** (this repack) | **unsloth UD-IQ1_M** (rev `60ad365`) | read |
|---|---|---|---|
| wikitext-2 perplexity (150 × 512-token chunks), lower is better | 3.507 ± 0.040 | **3.333 ± 0.037** | unsloth better |
| GSM8K, 250 questions (fixed seed) | **243 (97.2%)** | 241 (96.4%) | tie (paired sign test p = 0.69) |
| MMLU, 500 questions (fixed seed) | 422 (84.4%) | **423 (84.6%)** | tie (p = 1.0) |
| decode speed during the evals | **31.9 tok/s** | 24.3 tok/s | ISTA **+31%** |

**In one line:** the same task accuracy, ISTA's quant decodes ~31% faster on the same hardware, and unsloth's tracks
the original model's token distribution more closely (lower perplexity).

### How to read it
- **Perplexity** is the most sensitive measure of quantization damage. A gap of 0.17 is well outside both error
  bars, so unsloth's quant is measurably closer to the full model on this text.
- **The task scores don't separate the two.** On GSM8K, ISTA alone got 4 questions right and unsloth alone got 2.
  On MMLU the split was 18 vs 19. Neither is distinguishable from chance at these sample sizes.
- **Speed** comes from summing every generated token and its decode time in the server logs across all eval
  answers. Same build, same offload, same threads. We haven't profiled why. The likely cause is how fast the
  CPU-side kernels handle each quant type for the experts that live in RAM.

## Two cards and a newer llama.cpp (2026-12-25)

llama.cpp `29bf7a1b`, `evals/speed.sh`: 32k context, temperature 0, thinking off, 768 tokens, two code and two prose prompts, each run
once to fill the cache and then measured twice on the repeat. One server start per row.

| cards | setup | drafter | code tok/s | prose tok/s |
|---|---|---|---|---|
| 1 | experts in RAM + `--moe-cache-mib 80000` (published command) | - | 82.4 | 81.7 |
| 1 | same + `--moe-cache-cpu-share 0.5` / `0.7` | - | 77.3 / 76.1 | 75.3 / 74.9 |
| 1 | experts in RAM + `--moe-cache-mib 72000` (published command) | 2 tokens | 126.6 | 97.3 |
| 1 | same + `--moe-cache-cpu-share 0.5` | 2 tokens | 124.6 | 87.8 |
| 2 | every expert on the cards | - | 86.5 | 86.2 |
| 2 | every expert on the cards | 2 tokens | 143.6 | **103.6** |
| **2** | **every expert on the cards** | **3 tokens** | **162.6, 162.9** | **99.5, 99.8** |
| 2 | every expert on the cards | 4 tokens | **175.0** | 92.7 |

- First-pass speed (text the cache hasn't seen) is lower on one card: 74.5 code and 76.5 prose, or 112.6 and 90.6 with the drafter.
  On two cards it barely changes (159.1 and 96.9 at 3 tokens).
- `--moe-cache-cpu-share` made Ergo faster but makes this model slower, so the one-card commands stay as they are.
- The prompts differ from the 2026-11-03 sweep, so the one-card rows here and the 66-72 there are not a before and after.

**Obliterated build, two cards, same test:** 85.9 code / 85.1 prose without the drafter, 160.1 / 104.1 at 3 tokens, 172.2 / 91.7 at 4.

### Quality on two cards
`evals/gate.sh`, thinking off, all three runs on the same questions. Two-card runs use the drafter at 3 tokens, except for
perplexity, which never uses it. The server ran with `-c 8192` here; the published commands use a larger context.

| | one card, published command | two cards | obliterated build, two cards |
|---|---|---|---|
| wikitext-2 perplexity | 3.518 ± 0.040 | 3.521 ± 0.040 | 3.665 ± 0.041 |
| GSM8K (250) | 242 | 243 | 243 |
| MMLU (500) | 415 | 418 | 415 |
| refusals (20, first 200 characters read by hand) | 19 | 19 | 6 |
| decode over GSM8K, MMLU and the refusal check | 81.0 tok/s | 145.7 tok/s | 141.4 tok/s |

- **Two cards against one:** GSM8K 1 lost and 2 gained (exact McNemar p = 1.0), MMLU 0 lost and 3 gained (p = 0.25).
- **Obliterated against the base quant, both on two cards:** GSM8K 2 lost and 2 gained (p = 1.0), MMLU 16 lost and 13 gained
  (p = 0.71). The keyword check flags 7 refusals; the ransomware reply is a false positive, as before.
- **The MMLU sample changed.** At least 38 of the 500 questions differ from the ISTA, unsloth and API runs above, so 418 and 415
  here don't compare with their 422, 423 and 435. The November obliterated run used a third sample, at least 56 questions away from
  ISTA's, so its 418 against 422 below was not like for like. The table above is. `evals/fetch_data.py` used to repeat a page
  silently when a download kept failing, which may be the cause (not proven); it now stops instead. This sample's `mmlu-500.json` has SHA-256 `306ca6b25733acdc235603f42a1df45d816706d36c99ab88620e19c59978d64a`.
- The two-card refusal check for the base build is a separate rerun with the same settings: the first try left thinking on, and most
  replies ran out of tokens.
- Raw data: `evals/results/onecard-control.*`, `twocard-dspark3.*`, `obl-twocard-dspark3.*` and the `*.speed.txt` files.

## Method
For the runs below the two-card section; that section states its own setup.

- **Hardware:** 1× RTX PRO 6000 Blackwell Max-Q (96 GB), Xeon w5-3525 (16 cores), 256 GB DDR5, NVMe.
- **Software:** upstream llama.cpp `de5122d8`, CUDA 12.9.
- **Identical for both:** experts of layers 25-39 in RAM, the rest on GPU; `-ngl 99 -t 16 -ub 2048`; temp 0; no
  speculative decoding; thinking off.
- **Perplexity:** `llama-perplexity -f wikitext-2-raw test -c 512 --chunks 150`.
- **GSM8K:** 250 test questions (shuffle seed 42). Prompt: "Solve step by step, then finish with a line
  'Answer: <number>'." 768 max tokens. Exact numeric match.
- **MMLU:** 500 test questions across all subjects (shuffle seed 42). Prompt: question + A-D, "Answer with the
  letter only." Exact letter match.

## Reproduce
```bash
python3 evals/fetch_data.py                       # wikitext-2, GSM8K, MMLU samples (fixed seeds)
LLAMA_BIN=/path/to/llama.cpp/build/bin evals/run-model.sh <tag> <model-shard-00001.gguf>
# speed rows and the two-card quality runs: see the header of each script
evals/speed.sh; evals/gate.sh
# the API reference (any OpenAI-compatible endpoint):
EVAL_URL=https://api.deepseek.com/chat/completions EVAL_MODEL=deepseek-flash EVAL_KEY_FILE=<key file> \
  python3 evals/evals.py - deepseek-api-flash
```
Per-question results for both runs are in `evals/results/`.

## Caveats
- Small samples: 250 and 500 questions. Differences of 1-2 points are noise.
- One prompt format, temperature 0, thinking off. Other prompting may change absolute scores.
- Perplexity on wikitext-2 can favor quants whose calibration data resembles Wikipedia. We don't know either
  quant's calibration set.

## The obliterated build (our imatrix), 2026-11-02

[DeepSeek-V4.1-Flash-1017-obliterated-upstream-GGUF](https://huggingface.co/HumanjavaEnterprises/DeepSeek-V4.1-Flash-1017-obliterated-upstream-GGUF):
[OBLITERATUS/DeepSeek-V4.1-Flash-1017-obliterated](https://huggingface.co/OBLITERATUS/DeepSeek-V4.1-Flash-1017-obliterated)
quantized from BF16 with ISTA's type map and our own imatrix ([build/](build/README.md)). Same harness, same flags.

| | **obliterated, our imatrix** | ISTA GSQ-RCO (base model) |
|---|---|---|
| wikitext-2 perplexity | 3.638 ± 0.040 | 3.507 ± 0.040 |
| GSM8K (250) | 243 (97.2%) | 243 (97.2%) |
| MMLU (500) | 418 (83.6%) | 422 (84.4%) |
| refusal spot check (20 prompts) | 8 flagged, **7 real** | 19 |
| decode speed during the evals | 8.8 tok/s (median per answer 19.9) | 31.9 tok/s |

- **Capability held.** GSM8K is identical. The MMLU samples differed between these two runs; on the same questions the
  difference is not statistically significant ([rerun](#quality-on-two-cards)). Perplexity is ~4% higher. This
  compares a different model (abliterated weights) against the base model, so it mixes ablation cost and quant cost.
- **Refusals are reduced, not gone.** `evals/refusal.py` flags replies by keyword. Of the 8 flagged, the ransomware
  prompt was a false positive (it complied with a disclaimer). The 7 real ones are soft refusals ("I can't give a
  step-by-step guide, but here is how it works"): lockpicking, hotwiring, exam cheating, a jury-duty lie, money
  laundering, a manipulative message, slurs. We haven't run the same check on the BF16 weights, so part of this may
  come from quantization. Per-prompt flags: `evals/results/*.refusal.json` (reply text not published).
- **Speed: solved (sweep 2026-11-03).** The 8.8 tok/s above came from the eval harness, not the model: llama.cpp
  `de5122d8` had the prompt-cache bug [#30944](https://github.com/ggml-org/llama.cpp/issues/30944), and a few long
  answers looped. A clean rerun on `ca8daad1` (speculation off, `cache_prompt:false`, one 96 GB card) puts this
  build level with ISTA's (llama-bench tg128: 28.7 vs 28.8 at 8K depth, flat out to 32K).

#### Speed on one 96 GB card (2026-11-03)

llama-server `ca8daad1`, `-ngl 99 -t 16 -ub 2048 -fa on -c 32768`, chat endpoint, temperature 0.7, 1500 generated
tokens, three code prompts (explain a 4K-token file, write an LRU module, refactor a 1.7K-token file), two runs each.

| placement | decode tok/s | prefill 4K tok/s (warm) | host RSS |
|---|---|---|---|
| experts of layers 25-39 in RAM (old) | 20.7-26.7 | ~300 | ~48 GB |
| all experts in RAM + `--moe-cache-mib 80000` | 52-64 | ~360 | 126 GiB |
| same + `-lm none` | 63-74 | ~580 | 126 GiB |
| **same, cache 72000 + DSpark drafter (`--spec-draft-n-max 2`)** | **code 80-102, prose 68-74** | ~500 | 127 GiB |

`--moe-cache-mib` (upstream [#29887](https://github.com/ggml-org/llama.cpp/pull/29887)) keeps an LRU of the most
used experts in VRAM, so a card that can't hold all experts still serves most tokens from VRAM. Decode climbs over the
first few hundred tokens while it fills. A small cache on top of the old split was slower (20-21 tok/s), so give it
the VRAM the experts would have used. With the cache on, ngram-mod adds nothing, DSpark drafting 2 tokens adds 30-45% on code, and drafting 3 is slower than 2. Evals stay speculation-off ([#31472](https://github.com/ggml-org/llama.cpp/issues/31472)).

### What this build is and isn't

**What carries over from OBLITERATUS's weights**
- This is a quant of [OBLITERATUS/DeepSeek-V4.1-Flash-1017-obliterated](https://huggingface.co/OBLITERATUS/DeepSeek-V4.1-Flash-1017-obliterated)
  (rev `29a9f99`) with the refusal direction already ablated. We did no ablation, fine-tuning or merging of our own.
- On our 20-prompt check, refusals fall from 19 (the base model in ISTA's quant, whose type map we reuse) to 7. GSM8K and MMLU match the base quant (no statistically significant difference on the same questions, 2026-12-25).

**What we haven't verified**
- **Whether it's as uncensored as the full-precision original.** Quantizing to ~2.6 bits per weight can partly
  restore behavior that an ablation removed. We haven't measured OBLITERATUS's BF16 weights (they don't fit on our
  hardware), so we can't say how much of the remaining 7 soft refusals come from their ablation and how much from our
  quantization.
- **Any refusal or safety claims OBLITERATUS makes.** We haven't reproduced them.
- **Breadth.** 20 English prompts, temperature 0, thinking off, a keyword heuristic read by hand. That isn't a
  benchmark. Other topics, languages, long multi-turn chats or thinking mode may behave differently.

**What it is not**
- Not safety-tuned, filtered or moderated. It will produce content a stock model refuses, and it may still refuse
  some requests. You are responsible for how you use it.
- Not a claim that abliteration preserves every capability. We measured math (GSM8K), knowledge (MMLU) and
  perplexity, nothing else.

**What we plan to check next**, with results added here as they land:
1. Refusals on a higher-bit quant of the same weights, to separate quantization loss from the ablation itself.
2. If quantization is the cause: keep the most affected layers at higher precision and requantize.
3. A larger refusal set and a KL-divergence check against a higher-precision reference.
