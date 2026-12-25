# Hy4.1-flash on one M5 Max with TensorFold

Tencent's Hy4.1-flash (42 layers, 512 experts a layer) on a single 128 GB MacBook Pro, with the model's own
drafter and a 1M context window.

Status: working. The engine changes are on [a TensorFold branch](https://github.com/ajensenwaud/TensorFold/tree/hy41-flash-exl3),
not in TensorFold itself yet. The model pack is not public yet, so for now this only runs where the pack was made.

## Running it

Needs an M5 Max with 128 GB, Zig 0.17.0 and Xcode's Metal toolchain.

```bash
brew install webp         # optional: WebP pictures
scripts/prepare.sh        # compile TensorFold's server, fetch the JPEG library it needs
./start.sh                # OpenAI API on 127.0.0.1:8888, model id Hy4.1-flash
./stop.sh
```

- Loading takes about three minutes.
- Settings live in `scripts/config.sh`. Override them in `scripts/local.sh`.
- Reads PNG, JPEG and WebP pictures, four a request. `VISION=0 ./start.sh` turns that off.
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

Greedy, one conversation, thinking off, at the end of each fill.

| Context | Writing code | Short answer | Prose | Reading the stretch up to there |
|---|---|---|---|---|
| 32K | 66 tok/s | 56 tok/s | 36 tok/s | 866 tok/s |
| 128K | 68 | 47 | 36 | 797 |
| 256K | 66 | 51 | 30 | 781 |
| 512K * | 69 | 45 | 39 | 647 |
| 1M * | 67 | 43 | 38 | 589 |

\* Measured before the last three prompt changes, so reading should now be faster there.

- Speeds move with the text: the drafter guesses code well and prose badly.
- Without the drafter it writes about 41 tok/s on short prompts.
- The Mac slows by about 18 % under sustained load, then recovers.

## Quality

Thinking off, greedy (`tools/quality.py`).

| | This pack | All 4-bit MLX |
|---|---|---|
| MMLU (600 questions) | 81.8 % | 84.0 % |
| GSM8K (100) | 94 % | 92 % |
| HumanEval (80) | 95.0 % | 92.5 % |

The MMLU gap is probably real: the 3-bit experts cost a little knowledge. The other two are within chance.

## Known limits

- No video.
- JPEG needs libjpeg-turbo 3.1.4.1 exactly; Homebrew's is newer and TensorFold refuses it. `prepare.sh` keeps its own copy.
- Small print can be "corrected": it read "soup nozzle" as "soup noodle". The image maths checks out against Tencent's.
- With thinking off, TensorFold still tells the model to think hard, and replies fall apart. The fix is
  [TensorFold #11640](https://github.com/ashhart/TensorFold/pull/11640). Thinking on, the default, works.
- A reused prompt can word its answer differently from a freshly read one: long prompts round slightly differently.

## What is here

- `tools/make_pack.py` makes the pack from Tencent's weights, `tools/merge_packs.py` joins two packs.
- `tools/bench/` holds the kernel benchmarks, `results/` the raw scores.

## Credits

Tencent for [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash), Ash Hart for
[TensorFold](https://github.com/ashhart/TensorFold), turboderp for [exllamav3](https://github.com/turboderp-org/exllamav3)'s
EXL3 format, the vLLM and oMLX contributors whose DFly2.1 code was the reference for the drafter.
