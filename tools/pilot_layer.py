"""Pilot: quantise a sample of one Hy4.1-flash layer to EXL3 on Metal, and time it.

- Checks each result by decoding it on the CPU and comparing it with the source weights.
- "none" runs have no calibration data. "synthetic" runs use made-up data, so only their timing counts.
- Usage: TF=<TensorFold tree> python3 tools/pilot_layer.py <model dir> <out.json>
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(os.environ["TF"]) / "tools"))
from exl3_quant.bridge import Exl3MetalQuantizer  # noqa: E402
from exl3_quant.convert import SafetensorsReader  # noqa: E402

LAYER = 14
EXPERTS = (0, 171, 342, 511)
# bits, codebook, fast mode (a narrower search that stays in on-chip memory)
EXPERT_RUNS = ((2.5, "mul1", False), (2.5, "mul1", True), (3, "mul1", False), (3, "mul1", True), (3, "mcg", False),
               (3.5, "mul1", False), (3.5, "mul1", True), (4, "mul1", False))
DENSE = ("shared_experts.gate_proj", "shared_experts.up_proj", "shared_experts.down_proj",
         "routed_expert_down_proj", "routed_expert_up_proj")


def expert(reader, index, proj):
    """One expert matrix as [out, in]; gate and up share a stacked tensor, gate first."""
    base = f"model.layers.{LAYER}.mlp.experts."
    name = base + ("down_proj" if proj == "down" else "gate_up_proj")
    _, rows, cols = reader.tensors[name].shape
    part = rows if proj == "down" else rows // 2
    skip = index * rows * cols + (part * cols if proj == "up" else 0)
    raw = reader.read_slice_f32_bytes(name, skip, part * cols)
    return np.frombuffer(raw, np.float32).reshape(part, cols)


def synthetic_hessian(k):
    """A well-formed but made-up Hessian: it exercises the calibrated path for timing only."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4 * k, k)) * np.geomspace(1, 0.05, k)
    h = (x.T @ x) / len(x)
    assert np.isfinite(h).all()   # numpy on macOS warns about this product even when it is fine
    return h


def run(q, w, name, bits, codebook, fast=False, hessian=None):
    start = time.perf_counter()
    qt = q.quantize_layer(w, hessian=hessian, bits=bits, codebook=codebook, fast_sram=fast)
    seconds = time.perf_counter() - start
    back = qt.dequantize(transpose_nk=True)
    snr = 10 * np.log10(float((w.astype(np.float64) ** 2).sum() / ((w - back).astype(np.float64) ** 2).sum()))
    return {"name": name, "bits": bits, "codebook": codebook, "fast": fast, "calibration": "none" if hessian is None else "synthetic",
            "shape": list(w.shape), "seconds": seconds, "snr_db": snr, "reported_snr_db": qt.stats.snr_db,
            "bytes": len(qt.trellis_bytes) + len(qt.suh_bytes) + len(qt.svh_bytes)}


def main(model, out):
    reader = SafetensorsReader(Path(model) / "pilot")
    rows = []
    with Exl3MetalQuantizer() as q:
        mats = [(f"expert{e}.{p}", expert(reader, e, p)) for e in EXPERTS for p in ("gate", "up", "down")]
        for how in EXPERT_RUNS:
            run(q, mats[0][1], "warm-up", *how)
            rows += [run(q, w, n, *how) for n, w in mats]
        h = synthetic_hessian(mats[0][1].shape[1])
        for how in EXPERT_RUNS:
            run(q, mats[0][1], "warm-up", *how, h)
            rows += [run(q, w, n, *how, h) for n, w in mats]
        for part in DENSE:
            name = f"model.layers.{LAYER}.mlp.{part}.weight"
            w = np.frombuffer(reader.read_f32_bytes(name), np.float32).reshape(reader.tensors[name].shape)
            rows += [run(q, w, part, bits, "mul1") for bits in (4, 5, 6)]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rows, indent=1) + "\n")

    groups = {}
    for r in rows:
        kind = "expert" if r["name"].startswith("expert") else r["name"]
        groups.setdefault((kind, r["bits"], r["codebook"], r["fast"], r["calibration"]), []).append(r)
    for (kind, bits, codebook, fast, cal), g in groups.items():
        snr = [r["snr_db"] for r in g]
        print(f"{kind:26s} {bits:>4} {codebook:5s} {'fast' if fast else 'full':5s} {cal:10s} {np.mean([r['seconds'] for r in g]):7.3f} s  "
              f"snr {np.mean(snr):6.2f} dB (min {min(snr):6.2f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
