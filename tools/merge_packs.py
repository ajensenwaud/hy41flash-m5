"""Join two finished packs of the same model: the experts from one, everything else (and the config) from the other.

- Usage: TF=<TensorFold tree> python3 tools/merge_packs.py <pack with experts> <pack with the rest> <new pack>
"""
import json
import shutil
import sys
from pathlib import Path

import make_pack as mp


def main(experts, rest, new):
    a, b, dst = mp.Source(experts), mp.Source(rest), Path(new)
    dst.mkdir(parents=True, exist_ok=True)
    units = {}
    for src, keep in ((a, True), (b, False)):
        for name in src.shard:
            if (".mlp.experts." in name) == keep:
                m = mp.LAYER.match(name)
                units.setdefault(int(m[1]) + 1 if m else 0, []).append((src, name))
    files = []
    for u in sorted(units):
        path = dst / f"model-{u + 1:05d}-of-{len(units):05d}.safetensors"
        files.append(path)
        if path.is_file():
            continue
        out = mp.Output(path, {name: tuple(src.entry(name)[2:]) for src, name in units[u]})
        for src, name in units[u]:
            mp.write_copy(src, out, name)
        out.close()
    mp.finish(b, dst, files)
    shutil.copy2(b.root / "config.json", dst / "config.json")  # finish wrote the 8-bit block


if __name__ == "__main__":
    main(*sys.argv[1:])
