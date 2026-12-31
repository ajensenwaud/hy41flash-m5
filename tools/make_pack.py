"""Make a Hy4.1-flash pack: EXL3 experts, 8-bit MLX for the other large weights, the rest copied as is.

- Writes one file a layer. Finished files are skipped, so a stopped run picks up where it left off.
- --follow waits for shards and tables that are still downloading.
- Experts average 3.5 bits: every down matrix and a quarter of the gate/up pairs at 4 bits, the rest at 3.
- No calibration data yet, so this is the baseline pack.
- --mlx4 makes a plain 4-bit MLX pack instead, to compare against: it runs on TensorFold's original expert path.
- --exl3 makes the pack without MLX: 4-bit EXL3 for the other large weights, 5-bit EXL3 lookup tables (--tables, a
  folder of engram.layers.N.safetensors), Tencent's BF16 for the rest. --experts takes a finished pack's EXL3 experts.
- Usage: TF=<TensorFold tree> python3 tools/make_pack.py <model dir> <pack dir> [--follow] [--layers 0,14]
  [--mlx4 | --exl3 --tables <dir> [--experts <pack>]]
"""
import argparse
import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(os.environ["TF"]) / "tools"))
from exl3_quant.bridge import CODEBOOK_MARKERS, Exl3MetalQuantizer  # noqa: E402

BITS = 8  # 4 with --mlx4
MLX_EXPERTS = False
EXL3 = False
DENSE_BITS = 4  # --exl3: every large matrix outside the experts
SIZES = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4, "U32": 4}
LAYER = re.compile(r"model\.layers\.(\d+)\.")
EXPERTS = re.compile(r"(model\.layers\.\d+\.mlp\.experts)\.(gate_up|down)_proj$")
TABLE = re.compile(r"engram_layer\.multi_head_embedding\.embedding\.weight$")
# the matrices TensorFold's Hy4 loader reads as MLX affine; the drafter and vision stay BF16
AFFINE = re.compile(
    r"^(model\.embed_tokens|lm_head|model\.layers\.\d+\.("
    r"self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|linear_gate|o_proj)"
    r"|self_attn\.compressed_indexer\.(token_key|query|head_weight)_projection"
    r"|mlp\.(shared_experts\.)?(gate|up|down)_proj|mlp\.routed_expert_(down|up)_proj"
    r"|engram_layer\.(value_proj|key_projs\.\d+)))\.weight$")
# the matrices --exl3 stores as EXL3; the embedding, kv_b, the indexer and the routers stay BF16, as TensorFold reads them
DENSE = re.compile(
    r"^(lm_head|model\.layers\.\d+\.("
    r"self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|linear_gate|o_proj)"
    r"|mlp\.(shared_experts\.)?(gate|up|down)_proj|mlp\.routed_expert_(down|up)_proj"
    r"|engram_layer\.(value_proj|key_projs\.\d+)))\.weight$")
SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
              "generation_config.json", "processor_config.json", "preprocessor_config.json",
              "video_preprocessor_config.json", "LICENSE")


def expert_bits(expert, proj):
    return 4 if proj == "down" or expert % 4 == 0 else 3


def kind(name):
    """How a tensor is written: experts, dense (both EXL3), affine (MLX) or copy."""
    if EXPERTS.match(name):
        return "affine" if MLX_EXPERTS else "experts"
    if EXL3:
        return "dense" if DENSE.match(name) else "copy"
    return "affine" if AFFINE.match(name) or TABLE.search(name) else "copy"


def padded(n):
    return -(-n // 128) * 128


def to_bf16(x):
    """Nearest-even BF16 words of an F32 array."""
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def affine(w, group):
    """MLX's affine codes for [rows, k], packed low bits first, fitted to the scale and bias as they are stored."""
    x = w.reshape(len(w), -1, group)
    lo, hi = x.min(-1), x.max(-1)
    top = (1 << BITS) - 1
    scale = np.maximum((hi - lo) / top, 1e-7)
    low_edge = np.abs(lo) > np.abs(hi)
    scale = np.where(low_edge, scale, -scale)
    edge = np.where(low_edge, lo, hi)
    zero = np.rint(edge / scale)
    scale = np.where(zero != 0, edge / np.where(zero != 0, zero, 1), scale)
    s, b = to_bf16(scale), to_bf16(np.where(zero != 0, edge, 0))
    codes = np.rint((x - from_bf16(b)[..., None]) / from_bf16(s)[..., None])
    codes = np.clip(codes, 0, top).astype(np.uint8).reshape(len(w), -1)
    if BITS == 4:
        codes = codes[:, ::2] | codes[:, 1::2] << 4
    return codes, s, b


class Source:
    """The original checkpoint, read by slices; a shard counts once its download is complete."""

    def __init__(self, root):
        self.root = Path(root)
        self.shard = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.headers = {}

    def ready(self, names):
        return all((self.root / self.shard[n]).is_file() for n in names)

    def entry(self, name):
        file = self.shard[name]
        if file not in self.headers:
            with open(self.root / file, "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                self.headers[file] = (8 + size, json.loads(f.read(size)))
        base, header = self.headers[file]
        e = header[name]
        return self.root / file, base + e["data_offsets"][0], e["dtype"], e["shape"]

    def raw(self, name, start, count):
        path, at, dtype, _ = self.entry(name)
        size = SIZES[dtype]
        data = np.fromfile(path, np.uint8, count * size, offset=at + start * size)
        if len(data) != count * size:
            raise IOError(f"short read of {name}")
        return data

    def values(self, name, start, count):
        if self.entry(name)[2] != "BF16":
            raise ValueError(f"{name} is not BF16")
        return from_bf16(self.raw(name, start, count).view(np.uint16))


def layout(unit):
    """Output tensors of one file, in order: name -> (dtype, shape)."""
    out = {}
    for src, name in unit:
        _, _, dtype, shape = src.entry(name)
        experts, how = EXPERTS.match(name), kind(name)
        if experts and how == "affine":
            count, rows, k = shape
            out[f"{name}.weight"] = ("U32", [count, rows, k * BITS // 32])
            out[f"{name}.scales"] = ("BF16", [count, rows, k // 64])
            out[f"{name}.biases"] = ("BF16", [count, rows, k // 64])
        elif how == "dense":
            n, k = padded(shape[0]), shape[1]
            base = name[: -len(".weight")]
            out[f"{base}.trellis"] = ("I16", [k // 16, n // 16, 16 * DENSE_BITS])
            out[f"{base}.suh"] = ("F16", [k])
            out[f"{base}.svh"] = ("F16", [n])
            out[f"{base}.mul1"] = ("I32", [1])
        elif experts:
            count, rows, k = shape
            projs = ("gate", "up") if experts[2] == "gate_up" else ("down",)
            n = rows // len(projs)
            if n % 128 or k % 128:
                raise ValueError(f"{name}: EXL3 needs multiples of 128")
            for e in range(count):
                for p in projs:
                    base = f"{experts[1]}.{e}.{p}_proj"
                    out[f"{base}.trellis"] = ("I16", [k // 16, n // 16, 16 * expert_bits(e, p)])
                    out[f"{base}.suh"] = ("F16", [k])
                    out[f"{base}.svh"] = ("F16", [n])
                    out[f"{base}.mul1"] = ("I32", [1])
        elif how == "affine":
            group = 32 if TABLE.search(name) else 64
            if shape[1] % group:
                raise ValueError(f"{name}: width is not whole groups of {group}")
            base = name[: -len(".weight")]
            out[f"{base}.weight"] = ("U32", [shape[0], shape[1] * BITS // 32])
            out[f"{base}.scales"] = ("BF16", [shape[0], shape[1] // group])
            out[f"{base}.biases"] = ("BF16", [shape[0], shape[1] // group])
        else:
            out[name] = (dtype, shape)
    return out


class Output:
    """One safetensors file with every tensor's place fixed up front, renamed into place when complete."""

    def __init__(self, path, tensors):
        self.path, self.tmp, self.at, self.left = path, path.with_suffix(".tmp"), {}, {}
        header, end = {"__metadata__": {"format": "pt" if EXL3 else "mlx"}}, 0
        for name, (dtype, shape) in tensors.items():
            size = SIZES[dtype] * int(np.prod(shape))
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [end, end + size]}
            self.at[name], self.left[name] = end, size
            end += size
        text = json.dumps(header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 64 + 56)  # data starts on a 64-byte boundary
        self.base = 8 + len(text)
        self.file = open(self.tmp, "wb")
        self.file.write(struct.pack("<Q", len(text)) + text)
        self.file.flush()

    def put(self, name, data, offset=0):
        view = memoryview(data).cast("B")
        sent = 0
        while sent < len(view):
            sent += os.pwrite(self.file.fileno(), view[sent:], self.base + self.at[name] + offset + sent)
        self.left[name] -= len(view)

    def close(self):
        short = [n for n, left in self.left.items() if left]
        if short:
            raise IOError(f"{self.path.name}: {len(short)} tensors incomplete, first {short[0]}")
        os.fsync(self.file.fileno())
        self.file.close()
        os.replace(self.tmp, self.path)


def write_exl3(out, q, w, bits, prefix):
    """One [n, k] matrix as an EXL3 tuple; returns its signal-to-noise ratio in dB."""
    t = q.quantize_layer(w, bits=bits, codebook="mul1", fast_sram=True)
    marker = struct.pack("<I", CODEBOOK_MARKERS["mul1"][1])
    for suffix, data in (("trellis", t.trellis_bytes), ("suh", t.suh_bytes), ("svh", t.svh_bytes), ("mul1", marker)):
        out.put(f"{prefix}.{suffix}", data)
    return t.stats.snr_db


def write_dense(src, out, q, name, stats):
    n, k = src.entry(name)[3]
    base = name[: -len(".weight")]
    snr = write_exl3(out, q, src.values(name, 0, n * k).reshape(n, k), DENSE_BITS, base)
    stats.append((DENSE_BITS, snr, base))


def write_experts(src, out, q, name, stats):
    base, kind = EXPERTS.match(name).groups()
    count, rows, k = src.entry(name)[3]
    projs = ("gate", "up") if kind == "gate_up" else ("down",)
    n = rows // len(projs)
    for e in range(count):
        for side, p in enumerate(projs):
            w = src.values(name, (e * rows + side * n) * k, n * k).reshape(n, k)
            bits = expert_bits(e, p)
            stats.append((bits, write_exl3(out, q, w, bits, f"{base}.{e}.{p}_proj"), f"{e}.{p}"))


def write_affine(src, out, name):
    shape = src.entry(name)[3]
    rows, k = int(np.prod(shape[:-1])), shape[-1]
    group = 32 if TABLE.search(name) else 64
    base = name[: -len(".weight")] if name.endswith(".weight") else name
    step = max(1, (64 << 20) // k)
    for r in range(0, rows, step):
        m = min(step, rows - r)
        codes, s, b = affine(src.values(name, r * k, m * k).reshape(m, k), group)
        for suffix, data in (("weight", codes), ("scales", s), ("biases", b)):
            data = np.ascontiguousarray(data)
            out.put(f"{base}.{suffix}", data, r * (data.nbytes // m))


def write_copy(src, out, name):
    total = int(np.prod(src.entry(name)[3]))
    for start in range(0, total, 64 << 20):
        data = src.raw(name, start, min(64 << 20, total - start))
        out.put(name, data, start * SIZES[src.entry(name)[2]])


def write_unit(q, path, unit):
    start = time.time()
    out, stats = Output(path, layout(unit)), []
    for src, name in unit:
        how = kind(name)
        if how in ("experts", "dense"):
            (write_experts if how == "experts" else write_dense)(src, out, q, name, stats)
        elif how == "affine":
            write_affine(src, out, name)
        else:
            write_copy(src, out, name)
    out.close()
    line = f"{path.name} {path.stat().st_size / 2**30:.2f} GiB in {time.time() - start:.0f} s"
    for bits in sorted({s[0] for s in stats}):
        snr = [s for s in stats if s[0] == bits]
        low = min(snr, key=lambda s: s[1])
        line += f"; {bits}-bit mean {np.mean([s[1] for s in snr]):.2f} dB, lowest {low[1]:.2f} ({low[2]})"
    print(line, flush=True)


def finish(src, dst, files):
    """The index, the config with its quantization block, and the tokenizer files."""
    where, total = {}, 0
    for path in files:
        with open(path, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, e in header.items():
            if name != "__metadata__":
                where[name] = path.name
                total += e["data_offsets"][1] - e["data_offsets"][0]
    index = {"metadata": {"total_size": total}, "weight_map": where}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index) + "\n")
    config = json.loads((src.root / "config.json").read_text())
    if EXL3:
        config["quantization_config"] = {"quant_method": "exl3", "bits": 3.5, "head_bits": DENSE_BITS}
    else:
        config["quantization"] = {"bits": BITS, "group_size": 64, "mode": "affine"}
    (dst / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in SIDE_FILES:
        if (src.root / name).is_file():
            shutil.copy2(src.root / name, dst / name)
    print(f"pack complete: {total / 2**30:.1f} GiB, {len(where)} tensors", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("pack")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--layers")
    p.add_argument("--mlx4", action="store_true")
    p.add_argument("--exl3", action="store_true")
    p.add_argument("--tables")
    p.add_argument("--experts")
    a = p.parse_args()
    if a.mlx4 and a.exl3 or a.exl3 != bool(a.tables) or a.experts and not a.exl3:
        p.error("--exl3 goes with --tables and, if wanted, --experts; not with --mlx4")
    global BITS, MLX_EXPERTS, EXL3
    EXL3 = a.exl3
    if a.mlx4:
        BITS, MLX_EXPERTS = 4, True
    src, dst = Source(a.model), Path(a.pack)
    dst.mkdir(parents=True, exist_ok=True)
    units = {}

    def add(source, name):
        m = LAYER.match(name)
        units.setdefault(int(m[1]) + 1 if m else 0, []).append((source, name))

    tables = []
    for name in sorted(src.shard):
        if EXL3 and TABLE.search(name):
            tables.append(Path(a.tables) / f"engram.layers.{LAYER.match(name)[1]}.safetensors")
        elif not (a.experts and EXPERTS.match(name)):
            add(src, name)
    if a.experts:
        made = Source(a.experts)
        for name in sorted(made.shard):
            if re.search(r"\.mlp\.experts\.\d+\.", name):
                add(made, name)
    missing = [str(t) for t in tables if not t.is_file()]
    if missing and not a.follow:
        p.error("no table at " + ", ".join(missing))
    paths = {u: dst / f"model-{u + 1:05d}-of-{len(units):05d}.safetensors" for u in units}
    wanted = {int(x) + 1 for x in a.layers.split(",")} if a.layers else set(units)
    with Exl3MetalQuantizer() as q:
        while True:
            todo = [u for u in sorted(wanted) if not paths[u].is_file()]
            ready = [u for u in todo if all(s.ready([n]) for s, n in units[u])]
            if not todo or not (ready or a.follow):
                break
            if ready:
                write_unit(q, paths[ready[0]], units[ready[0]])
            else:
                time.sleep(30)
    if all(f.is_file() for f in paths.values()):
        for t in tables:
            while not t.is_file():
                time.sleep(30)
            if not (dst / t.name).is_file():
                shutil.copy2(t, dst / t.name)
        finish(src, dst, [paths[u] for u in sorted(paths)] + [dst / t.name for t in tables])
    else:
        print(f"{sum(not f.is_file() for f in paths.values())} of {len(paths)} files still to make")


if __name__ == "__main__":
    main()
