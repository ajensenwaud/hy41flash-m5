"""Compare packs on public questions, thinking off, greedy.

- mmlu: 600 multiple choice; scores the letter picked, and how likely the right letter was.
- gsm8k: 100 maths word problems; the last number must match.
- humaneval: 80 coding tasks; each answer is run against its tests in a separate process.
- Usage: python3 tools/quality.py <port> <out.json>
"""
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROWS = "https://datasets-server.huggingface.co/rows?dataset={}&config={}&split=test&offset={}&length={}"
CACHE = Path.home() / ".cache" / "hy41flash"
MODE, END = 120039, 120025  # the reasoning_mode and end-of-turn tokens


def rows(name, config, count, total):
    """`count` rows in blocks of 20 spread evenly over the test set."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name.replace('/', '_')}-{count}.json"
    if not path.is_file():
        out, blocks = [], count // 20
        for i in range(blocks):
            url = ROWS.format(name.replace("/", "%2F"), config, i * (total - 20) // max(1, blocks - 1), 20)
            for attempt in range(6):
                try:
                    out += [r["row"] for r in json.load(urllib.request.urlopen(url, timeout=60))["rows"]]
                    break
                except OSError:
                    time.sleep(5 * (attempt + 1))
        assert len(out) == count, (name, len(out))
        path.write_text(json.dumps(out))
    return json.loads(path.read_text())


class Model:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"
        self.off = self.post("/tokenize", {"model": "m", "prompt": "reasoning_effort:no_think", "add_special_tokens": False})["tokens"]

    def post(self, path, body):
        r = urllib.request.Request(self.base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=600))

    def ask(self, text, tokens, **more):
        """The chat prompt with thinking off, written by hand: the server's own says high until #11640 lands."""
        ids = self.post("/v1/chat/completions/render", {"model": "m", "messages": [{"role": "user", "content": text}], "reasoning_effort": "none"})["prompt_token_ids"]
        ids = ids[: ids.index(MODE) + 1] + self.off + ids[ids.index(END) :]
        return self.post("/v1/completions", {"model": "m", "prompt": ids, "max_tokens": tokens, "temperature": 0, **more})["choices"][0]


def mmlu(m):
    right, loss, unseen = [], [], 0
    for r in rows("cais/mmlu", "all", 600, 14042):
        q = r["question"] + "\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCD", r["choices"])) + "\n\nAnswer with one letter only."
        c = m.ask(q, 1, logprobs=5)
        top = {k.strip(): v for k, v in reversed(list(c["logprobs"]["top_logprobs"][0].items()))}
        want = "ABCD"[r["answer"]]
        right.append(c["text"].strip() == want)
        unseen += want not in top
        loss.append(-top.get(want, min(top.values())))
    return {"right": right, "loss": loss, "not_in_top5": unseen}


def gsm8k(m):
    right = []
    for r in rows("openai/gsm8k", "main", 100, 1319):
        text = m.ask(r["question"] + "\n\nEnd with the final number on its own line.", 600)["text"]
        want = r["answer"].split("####")[1].strip().replace(",", "")
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        right.append(bool(nums) and abs(float(nums[-1].replace(",", "").rstrip(".")) - float(want)) < 1e-6)
    return {"right": right}


def humaneval(m):
    right = []
    for r in rows("openai/openai_humaneval", "openai_humaneval", 80, 164):
        text = m.ask("Complete this Python function. Reply with the whole function in one code block.\n\n```python\n" + r["prompt"] + "```", 700)["text"]
        code = re.search(r"```(?:python)?\n(.*?)(?:```|$)", text, re.S)
        body = r["prompt"] + "\n    pass\n\n" + (code[1] if code else text) + "\n" + r["test"] + f"\ncheck({r['entry_point']})\n"
        with tempfile.TemporaryDirectory() as d:
            try:
                p = subprocess.run([sys.executable, "-I", "-c", body], cwd=d, capture_output=True, timeout=10)
                right.append(p.returncode == 0)
            except subprocess.TimeoutExpired:
                right.append(False)
    return {"right": right}


def main(port, out):
    m, res = Model(port), {}
    for task in (mmlu, gsm8k, humaneval):
        start = time.time()
        r = res[task.__name__] = task(m)
        n, k = len(r["right"]), sum(r["right"])
        extra = f", mean loss {sum(r['loss']) / n:.4f}, right letter outside top 5: {r['not_in_top5']}" if "loss" in r else ""
        print(f"{task.__name__}: {k}/{n} = {k / n:.1%} (+-{math.sqrt(k / n * (1 - k / n) / n):.1%}){extra}, {time.time() - start:.0f} s", flush=True)
        Path(out).write_text(json.dumps(res) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
