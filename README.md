# Hy4.1-flash on one M5 Max with TensorFold

Tencent's Hy4.1-flash (42 layers, 512 experts a layer) on a single 128 GB M5 Max. 1M context, includes drafter.

Two sets of weights, one switch:

| `WEIGHTS=` | Experts | Everything else large | Download |
|---|---|---|---|
| `exl3` (default) | EXL3, 3.5 bits on average | EXL3 4-bit | [Hy4.1-flash-EXL3-3.5](https://huggingface.co/ajensenwaud/Hy4.1-flash-EXL3-3.5), 114 GB |
| `mlx` | the same | MLX 4-bit | [Hy4.1-flash-EXL3-3.5-MLX4](https://huggingface.co/ajensenwaud/Hy4.1-flash-EXL3-3.5-MLX4), 112 GB |

## Running it

What you need:
- An M5 Max with 128 GB, and about 120 GB of free disk for each set of weights
- Zig 0.17.0 and Xcode's Metal toolchain

```bash
brew install webp         # optional: WebP pictures
scripts/prepare.sh        # compile TensorFold's server and the libraries it needs, in ~/.hy41flash
scripts/fetch_pack.sh     # the weights from Hugging Face (pinned), every large file checked
./start.sh                # OpenAI API on 127.0.0.1:8888, model id Hy4.1-flash
./stop.sh
```

To switch weights:

```bash
./stop.sh
WEIGHTS=mlx scripts/fetch_pack.sh   # once
WEIGHTS=mlx ./start.sh
```

- Each set keeps its own folder in `~/Models`, so switching back downloads nothing.
- Put `WEIGHTS=mlx` in `scripts/local.sh` to make it stick.
- Loading takes one to three minutes.
- Settings live in `scripts/config.sh`. Override them in `scripts/local.sh`.
- Reads PNG, JPEG and WebP pictures, four a request. `VISION=0 ./start.sh` turns that off.
- Takes tool calls and JSON schemas.
- `CONTEXT=262144 ./start.sh` leaves more memory for other apps.

## Model

| | `exl3` | `mlx` |
|---|---|---|
| Experts | EXL3, 3.5 bits on average (a mix of 3-bit and 4-bit) | the same files |
| Other large matrices | EXL3 4-bit | MLX 4-bit |
| Lookup tables, left on the SSD | EXL3 5-bit, 38 GiB | MLX 4-bit, 35 GiB |
| Embedding and small matrices | bf16, as released | MLX 4-bit |
| Size on disk | 106 GiB | 104 GiB |
| Memory at 1M context, pictures on | 85.9 GiB | 85.6 GiB |

- The drafter is bf16 on disk in both. TensorFold makes it 8-bit as it loads, in MLX's layout. `DRAFT_BITS=16` keeps it bf16.
- EXL3 is closer to Tencent's weights at the same 4 bits: 23.4 dB against about 21. The tables: 29.9 dB against 21.8.

## Speed

Greedy, one conversation, thinking off, at the end of each fill, with the server set to 1M (`tools/speed.py`). `exl3`:

| Context | Writing code | Short answer | Prose | Drafter off | Reading the stretch up to there |
|---|---|---|---|---|---|
| 32K | 64 tok/s | 51 tok/s | 36 tok/s | 27 tok/s | 772 tok/s |
| 128K | 64 tok/s | 47 tok/s | 40 tok/s | 26 tok/s | 728 tok/s |
| 256K | 59 tok/s | 48 tok/s | 36 tok/s | 27 tok/s | 683 tok/s |
| 512K | 58 tok/s | 40 tok/s | 34 tok/s | 26 tok/s | 654 tok/s |
| 1M | 62 tok/s | 50 tok/s | 33 tok/s | 27 tok/s | 618 tok/s |

Both sets on the same engine, one after the other, `mlx` second on a warmer Mac:

| | `exl3` | `mlx` |
|---|---|---|
| Writing code, 32K and 128K | 63 and 64 tok/s | 63 and 62 tok/s |
| Short answer | 46 and 46 tok/s | 51 and 41 tok/s |
| Prose | 36 and 40 tok/s | 40 and 37 tok/s |
| Drafter off | 27 and 26 tok/s | 28 and 28 tok/s |
| Reading | 770 and 714 tok/s | 691 and 643 tok/s |

- With the drafter on, the two are even. With it off, `exl3` is about 6 % slower.
- The same prompt gives the same answer with the drafter or without.
- Speeds move with the text: the drafter guesses code well and prose badly.
- A rested Mac is faster: `mlx` has reached 70 tok/s on code after ten minutes' rest.

## Quality

Thinking off, greedy (`tools/quality.py`):

| | `exl3` | `mlx` | All 4-bit MLX |
|---|---|---|---|
| MMLU (600 questions) | 82.5 % | 81.8 % | 84.0 % |
| GSM8K (100) | 91 % | 94 % | 92 % |
| HumanEval (80) | 96.2 % | 95.0 % | 92.5 % |

`exl3` and `mlx` are within chance of each other.

Thinking on, at Tencent's sampling (temperature 0.9, top-p 1), one try a question (`tools/benchmark.py`), `mlx` only:

| Test | Questions | Right | Ran out of room |
|---|---|---|---|
| HumanEval, coding | all 164 | 95.7 % | 7 |
| GSM8K, maths | 200 | 97.0 % | 0 |
| MMLU-Pro, hard knowledge | 100 | 84.0 % | 4 |

## Known limits

- No video.
- One conversation at a time: a second request waits for the first.
- JPEG needs libjpeg-turbo 3.1.4.1 exactly; Homebrew's is newer and TensorFold refuses it. `prepare.sh` keeps its own copy.
- Small print can be "corrected": it read "soup nozzle" as "soup noodle". The image maths checks out against Tencent's.
- With thinking off, TensorFold still tells the model to think hard, and replies fall apart. The fix is
  [TensorFold #11640](https://github.com/ashhart/TensorFold/pull/11640). Thinking on, the default, works.

## What is here

- `scripts/` holds the settings, the build and the download.
- `tools/make_pack.py` makes the packs from Tencent's weights, `tools/merge_packs.py` joins two packs.
- `tools/bench/` holds the kernel benchmarks, `results/` the raw scores.

## Credits and licence

Thanks to Tencent for [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash), Ash Hart for
[TensorFold](https://github.com/ashhart/TensorFold), turboderp for [exllamav3](https://github.com/turboderp-org/exllamav3)'s
EXL3 format, 0xBakeer for the EXL3 lookup tables, and the vLLM and oMLX contributors whose DFly2.1 code was the reference for the drafter. Full list in
`CREDITS.md`.

Recipe code: BSD 3-Clause. TensorFold and the changes to it: Apache-2.0. The model: Tencent Hy License 1.0, with a copy
in the pack.
