# Hy4.1-flash on one M5 Max with TensorFold

Tencent's Hy4.1-flash (42 layers, 512 experts a layer) on a single 128 GB MacBook Pro, with the model's own
drafter and a 1M context window.

Status: working. TensorFold is taking the engine changes piece by piece: the experts are in
([#11954](https://github.com/ashhart/TensorFold/pull/11954)). In review: the drafter
([#11955](https://github.com/ashhart/TensorFold/pull/11955)), 1M context
([#12007](https://github.com/ashhart/TensorFold/pull/12007)), faster reading
([#12191](https://github.com/ashhart/TensorFold/pull/12191), [#12192](https://github.com/ashhart/TensorFold/pull/12192))
and images ([#12193](https://github.com/ashhart/TensorFold/pull/12193)). Until they land, this recipe builds
[a branch](https://github.com/ajensenwaud/TensorFold/tree/hy41-flash-exl3) with all of it.

The model: [ajensenwaud/Hy4.1-flash-EXL3-3.5-MLX4](https://huggingface.co/ajensenwaud/Hy4.1-flash-EXL3-3.5-MLX4).

## Running it

What you need:
- An M5 Max with 128 GB, and about 120 GB of free disk
- Zig 0.17.0 and Xcode's Metal toolchain
- The 140 W charger: on a 65 W one the battery drains under load and the Mac slows down a lot

```bash
brew install webp         # optional: WebP pictures
scripts/prepare.sh        # compile TensorFold's server and the libraries it needs, in ~/.hy41flash
scripts/fetch_pack.sh     # the model from Hugging Face (pinned, 112 GB), every large file checked
./start.sh                # OpenAI API on 127.0.0.1:8888, model id Hy4.1-flash
./stop.sh
```

- Loading takes about three minutes.
- Settings live in `scripts/config.sh`. Override them in `scripts/local.sh`.
- Reads PNG, JPEG and WebP pictures, four a request. `VISION=0 ./start.sh` turns that off.
- Takes tool calls and JSON schemas.
- `CONTEXT=262144 ./start.sh` leaves more memory for other apps.

## Model

| | |
|---|---|
| Experts | EXL3, 3.5 bits on average (a mix of 3-bit and 4-bit) |
| Everything else | MLX 4-bit |
| Drafter | bf16 on disk, 8-bit once loaded |
| Size on disk | 104 GiB, of which 35 GiB is a lookup table that stays on the SSD |
| Memory at 1M context | 87.1 GiB with pictures on, just after loading |

## Speed

Greedy, one conversation, thinking off, at the end of each fill, with the server set to 1M (`tools/speed.py`).

| Context | Writing code | Short answer | Prose | Drafter off | Reading the stretch up to there |
|---|---|---|---|---|---|
| 32K | 61 tok/s | 41 tok/s | 31 tok/s | 27 tok/s | 546 tok/s |
| 128K | 60 tok/s | 41 tok/s | 35 tok/s | 27 tok/s | 600 tok/s |
| 256K | 58 tok/s | 43 tok/s | 36 tok/s | 28 tok/s | 596 tok/s |
| 512K | 58 tok/s | 44 tok/s | 32 tok/s | 28 tok/s | 590 tok/s |
| 1M | 62 tok/s | 46 tok/s | 38 tok/s | 29 tok/s | 577 tok/s |

- The same prompt gives the same answer, read fresh or reused, with the drafter or without.
- Speeds move with the text: the drafter guesses code well and prose badly.
- The table is the slow case: measured after a night of non-stop use.

After ten minutes' rest the same 1M server is faster (average of two runs):

| Context | Writing code | Short answer | Prose | Drafter off | Reading the stretch up to there |
|---|---|---|---|---|---|
| 32K | 70 tok/s | 45 tok/s | 39 tok/s | 31 tok/s | 602 and 772 tok/s |
| 128K | 70 tok/s | 47 tok/s | 44 tok/s | 30 tok/s | 800 tok/s |

A 256K window writes no faster, and reads no faster at 128K. It only saves memory.

## Quality

Thinking on, at Tencent's sampling (temperature 0.9, top-p 1), one try a question (`tools/benchmark.py`).

| Test | Questions | Right | Ran out of room |
|---|---|---|---|
| HumanEval, coding | all 164 | 95.7 % | 7 |
| GSM8K, maths | 200 | 97.0 % | 0 |
| MMLU-Pro, hard knowledge | 100 | 84.0 % | 4 |

- An answer gets 16,384 tokens, thinking included. One that runs out counts as wrong.
- These are samples: with 100 or 200 questions, a score can be several points off either way.
- Tencent's card has no thinking-on scores for these tests, only the base model's. On MMLU-Pro that is 71.1, with five examples in the prompt.

Against an all-4-bit pack, to see what the 3-bit experts cost:

Thinking off, greedy (`tools/quality.py`).

| | This pack | All 4-bit MLX |
|---|---|---|
| MMLU (600 questions) | 81.8 % | 84.0 % |
| GSM8K (100) | 94 % | 92 % |
| HumanEval (80) | 95.0 % | 92.5 % |

The MMLU gap is probably real: the 3-bit experts cost a little knowledge. The other two are within chance.

## Known limits

- No video.
- One conversation at a time: a second request waits for the first.
- JPEG needs libjpeg-turbo 3.1.4.1 exactly; Homebrew's is newer and TensorFold refuses it. `prepare.sh` keeps its own copy.
- Small print can be "corrected": it read "soup nozzle" as "soup noodle". The image maths checks out against Tencent's.
- With thinking off, TensorFold still tells the model to think hard, and replies fall apart. The fix is
  [TensorFold #11640](https://github.com/ashhart/TensorFold/pull/11640). Thinking on, the default, works.

## What is here

- `scripts/` holds the settings, the build and the download.
- `tools/make_pack.py` makes the pack from Tencent's weights, `tools/merge_packs.py` joins two packs.
- `tools/bench/` holds the kernel benchmarks, `results/` the raw scores.

## Credits and licence

Thanks to Tencent for [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash), Ash Hart for
[TensorFold](https://github.com/ashhart/TensorFold), turboderp for [exllamav3](https://github.com/turboderp-org/exllamav3)'s
EXL3 format, the vLLM and oMLX contributors whose DFly2.1 code was the reference for the drafter. Full list in
`CREDITS.md`.

Recipe code: BSD 3-Clause. TensorFold and the changes to it: Apache-2.0. The model: Tencent Hy License 1.0, with a copy
in the pack.
