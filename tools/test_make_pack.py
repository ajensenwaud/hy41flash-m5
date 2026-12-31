"""Convert a tiny made-up model and read the pack back. Usage: TF=<TensorFold tree> python3 tools/test_make_pack.py"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import make_pack as mp
from exl3_quant.bridge import dequantize_exl3

rng = np.random.default_rng(0)
L = "model.layers.0."
SHAPES = {
    "model.embed_tokens.weight": [40, 128], "lm_head.weight": [40, 128], "model.norm.weight": [128],
    "model.dfly_layers.0.self_attn.q_a_proj.weight": [64, 128], "vit.layers.0.self_attn.q_proj.weight": [64, 64],
    L + "self_attn.q_a_proj.weight": [64, 128], L + "mlp.gate.weight": [5, 128],
    L + "mlp.shared_experts.up_proj.weight": [128, 128], L + "mlp.experts.gate_up_proj": [5, 512, 128],
    L + "mlp.experts.down_proj": [5, 128, 256], L + "engram_layer.multi_head_embedding.embedding.weight": [1000, 96],
}


def read(pack, name):
    path = pack / json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"][name]
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        e = json.loads(f.read(size))[name]
        assert (8 + size) % 64 == 0
        f.seek(8 + size + e["data_offsets"][0])
        return e["dtype"], e["shape"], f.read(e["data_offsets"][1] - e["data_offsets"][0])


def bf16(raw, shape):
    return mp.from_bf16(np.frombuffer(raw, np.uint16)).reshape(shape)


with tempfile.TemporaryDirectory() as tmp:
    src, pack = Path(tmp) / "src", Path(tmp) / "pack"
    src.mkdir()
    want, header, blob = {}, {}, b""
    for name, shape in SHAPES.items():
        words = mp.to_bf16(rng.standard_normal(shape).astype(np.float32) * 0.02)
        want[name] = mp.from_bf16(words)
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [len(blob), len(blob) + words.nbytes]}
        blob += words.tobytes()
    text = json.dumps(header).encode()
    (src / "a.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + blob)
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict.fromkeys(SHAPES, "a.safetensors")}))
    (src / "config.json").write_text('{"model_type": "hy_v4_flash"}')
    cmd = [sys.executable, str(Path(mp.__file__)), str(src), str(pack)]

    part = subprocess.run(cmd + ["--layers", "0"], check=True, capture_output=True, text=True).stdout
    assert "1 of 2 files still to make" in part and not (pack / "config.json").exists()
    first = (pack / "model-00002-of-00002.safetensors").stat().st_mtime_ns
    subprocess.run(cmd, check=True)
    assert (pack / "model-00002-of-00002.safetensors").stat().st_mtime_ns == first, "a finished layer was redone"
    assert json.loads((pack / "config.json").read_text())["quantization"] == {"bits": 8, "group_size": 64, "mode": "affine"}

    for name, w in want.items():
        if mp.EXPERTS.match(name):
            continue
        dtype, shape, raw = read(pack, name)
        if not (mp.AFFINE.match(name) or mp.TABLE.search(name)):
            assert dtype == "BF16" and raw == mp.to_bf16(w).tobytes(), name
            continue
        group = 32 if mp.TABLE.search(name) else 64
        assert dtype == "U32" and shape == [w.shape[0], w.shape[1] // 4], name
        codes = np.frombuffer(raw, np.uint8).reshape(len(w), -1, group)
        s, b = (bf16(*reversed(read(pack, name.replace(".weight", x))[1:])) for x in (".scales", ".biases"))
        back = (codes * s[..., None] + b[..., None]).reshape(w.shape)
        worst = np.abs(back - w).max() / np.abs(s).max()
        assert worst < 1.5, (name, worst)
        print(f"{name}: worst error {worst:.2f} steps")

    counts = {3: 0, 4: 0}
    for e in range(5):
        for p, side in (("gate", 0), ("up", 1), ("down", 0)):
            w = want[L + "mlp.experts." + ("down_proj" if p == "down" else "gate_up_proj")][e]
            w = w if p == "down" else w[side * 256 : (side + 1) * 256]
            base = f"{L}mlp.experts.{e}.{p}_proj"
            dtype, shape, trellis = read(pack, base + ".trellis")
            bits = shape[2] // 16
            counts[bits] += 1
            assert dtype == "I16" and shape[:2] == [w.shape[1] // 16, w.shape[0] // 16]
            assert struct.unpack("<I", read(pack, base + ".mul1")[2])[0] == 0x83DCD12D
            back = dequantize_exl3(trellis, read(pack, base + ".suh")[2], read(pack, base + ".svh")[2], k_pad=w.shape[1],
                                   n_pad=w.shape[0], bits=bits, codebook="mul1", transpose_nk=True)
            snr = 10 * np.log10((w**2).sum() / ((w - np.asarray(back).reshape(w.shape)) ** 2).sum())
            assert snr > (14 if bits == 3 else 20), (base, bits, snr)
    print("expert matrices by bits:", counts)

    four = Path(tmp) / "four"
    subprocess.run([sys.executable, str(Path(mp.__file__)), str(src), str(four), "--mlx4"], check=True)
    for name in (L + "mlp.experts.gate_up_proj", L + "self_attn.q_a_proj", "lm_head"):
        w = want.get(name, want.get(name + ".weight"))
        raw = np.frombuffer(read(four, name + ".weight")[2], np.uint8)
        codes = np.stack([raw & 15, raw >> 4], -1).reshape(-1, w.shape[-1] // 64, 64)
        s, b = (bf16(read(four, name + x)[2], codes.shape[:2]) for x in (".scales", ".biases"))
        back = (codes * s[..., None] + b[..., None]).reshape(w.shape)
        # MLX makes zero exact, which can move the far end by half a step on top of rounding
        worst, snr = np.abs(back - w).max() / np.abs(s).max(), 10 * np.log10((w**2).sum() / ((w - back) ** 2).sum())
        print(f"4-bit {name}: worst error {worst:.2f} steps, snr {snr:.1f} dB")
        assert worst < 1.1 and snr > 18, name

    tables, full = Path(tmp) / "tables", Path(tmp) / "full"
    tables.mkdir()
    table = L + "engram_layer.multi_head_embedding.embedding.trellis"
    head = json.dumps({table: {"dtype": "I16", "shape": [1000, 31], "data_offsets": [0, 62000]}}).encode()
    head += b" " * (-(8 + len(head)) % 64)
    (tables / "engram.layers.0.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + rng.bytes(62000))
    run = [sys.executable, str(Path(mp.__file__)), str(src), str(full), "--exl3", "--tables"]
    assert "no table at" in subprocess.run(run + [tmp], capture_output=True, text=True).stderr
    subprocess.run(run + [str(tables), "--experts", str(pack)], check=True)
    names = json.loads((full / "model.safetensors.index.json").read_text())["weight_map"]
    assert not [n for n in names if n.endswith((".scales", ".biases"))], "MLX left in the EXL3 pack"
    config = json.loads((full / "config.json").read_text())
    assert "quantization" not in config and config["quantization_config"]["quant_method"] == "exl3"
    assert names[table] == "engram.layers.0.safetensors" and len(read(full, table)[2]) == 62000
    for part in ("trellis", "suh", "svh", "mul1"):
        name = f"{L}mlp.experts.3.up_proj.{part}"
        assert read(full, name) == read(pack, name), name
    for name in ("model.embed_tokens.weight", L + "mlp.gate.weight", "model.dfly_layers.0.self_attn.q_a_proj.weight"):
        assert read(full, name) == ("BF16", list(want[name].shape), mp.to_bf16(want[name]).tobytes()), name
    for name in ("lm_head", L + "self_attn.q_a_proj", L + "mlp.shared_experts.up_proj"):
        w = want[name + ".weight"]
        dtype, shape, trellis = read(full, name + ".trellis")
        n = mp.padded(len(w))
        assert dtype == "I16" and shape == [w.shape[1] // 16, n // 16, 64], (name, shape)
        back = dequantize_exl3(trellis, read(full, name + ".suh")[2], read(full, name + ".svh")[2], k_pad=w.shape[1],
                               n_pad=n, bits=4, codebook="mul1", transpose_nk=True)
        back = np.asarray(back).reshape(n, w.shape[1])[: len(w)]
        snr = 10 * np.log10((w**2).sum() / ((w - back) ** 2).sum())
        print(f"EXL3 {name}: snr {snr:.1f} dB")
        assert snr > 20, (name, snr)
print("ok")
