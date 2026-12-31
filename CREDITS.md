# Credits

This recipe stands on other people's work. Thank you to:

- **Tencent** for [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) (Tencent Hy License 1.0), with its DFly2.1
  drafter and image tower. The pack changes Tencent's weights: they are quantised.
- **TensorFold** ([ashhart/TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0) by Ash Hart. The engine, its
  server, kernels and build are TensorFold's. The changes this recipe needs stay under Apache-2.0.
- **turboderp** for [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT) and its EXL3 format.
- **0xBakeer** for the 5-bit EXL3 lookup tables, taken as they are from
  [TandemLLM-Hy4.1-flash-EXL3-3.5](https://huggingface.co/0xBakeer/TandemLLM-Hy4.1-flash-EXL3-3.5) (Tencent Hy License 1.0).
- **Apple's MLX** ([ml-explore/mlx](https://github.com/ml-explore/mlx), MIT) for the 4-bit format of the `mlx` weights.
- **vLLM** ([vllm-project/vllm](https://github.com/vllm-project/vllm), Apache-2.0) and **oMLX**: their DFly2.1 code was
  the reference for the drafter.
- **Zig** ([ziglang.org](https://ziglang.org), MIT): the compiler TensorFold is built with.
- **xgrammar** ([mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar), Apache-2.0) for forced tool calls and JSON schemas.
- **libjpeg-turbo** ([libjpeg-turbo.org](https://libjpeg-turbo.org), IJG/BSD-style) and **libwebp**
  ([chromium.googlesource.com/webm/libwebp](https://chromium.googlesource.com/webm/libwebp), BSD-3-Clause) for JPEG and
  WebP pictures.
- The makers of MMLU, GSM8K and HumanEval (all MIT), used in the quality check.

Any errors in this recipe are mine, not theirs.
