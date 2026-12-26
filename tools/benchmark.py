"""Quality on public questions, thinking on, at Tencent's sampling (temperature 0.9, top-p 1, fixed seeds).

- humaneval: all 164 coding tasks; each answer runs against its tests with no network and no writes outside a temp folder.
- gsm8k: up to 500 maths word problems.
- mmlu_pro: up to 500 questions with up to ten options, ordered so that the first 100 hold every subject in proportion.
- An answer that runs out of tokens counts as wrong. Run it again to carry on where it stopped.
- Usage: python3 tools/benchmark.py PORT OUT_DIR [--first N] [test ...]
"""
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

CACHE = Path.home() / ".cache" / "hy41flash" / "benchmark"
API = "https://datasets-server.huggingface.co"
MOST = 16384  # tokens an answer may take, thinking included
LETTERS = "ABCDEFGHIJ"
SANDBOX = '(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (subpath "{}") (literal "/dev/null"))'


def fetch(url):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return r.read()
        except OSError:
            time.sleep(5 * (attempt + 1))
    raise SystemExit("cannot reach " + url.split("?")[0])


def rows(dataset, config, split, count):
    """`count` rows in blocks of up to 20 spread evenly over the split."""
    path = CACHE / f"{dataset.replace('/', '_')}-{config}-{split}-{count}.json"
    if not path.is_file():
        at = lambda offset, n: json.loads(fetch(f"{API}/rows?" + urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": n})))
        total = at(0, 1)["num_rows_total"]
        count, out = min(count, total), []
        blocks = -(-count // 20)
        for i in range(blocks):
            n = min(20, count - len(out))
            out += [r["row"] for r in at(len(out) + i * (total - count) // max(1, blocks - 1), n)["rows"]]
        assert len(out) == count and len({json.dumps(r) for r in out}) == count, (dataset, config, len(out), count)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
    return json.loads(path.read_text())


def choice(question, options):
    listed = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"{question}\n\n{listed}\n\nFinish with one line: Answer: followed by the letter of the right option."


def humaneval():
    for r in rows("openai/openai_humaneval", "openai_humaneval", "test", 164):
        yield r["task_id"], "Complete this Python function. Reply with the whole function, imports included, in one code block.\n\n" + r["prompt"], r


def gsm8k():
    for i, r in enumerate(rows("openai/gsm8k", "main", "test", 500)):
        yield str(i), r["question"] + "\n\nFinish with one line: Answer: followed by the number only.", r["answer"].split("####")[1].strip()


def mmlu_pro():
    found = rows("TIGER-Lab/MMLU-Pro", "default", "test", 500)
    # the set is sorted by subject: take every fifth question, then those between
    for r in [r for start in (0, 2, 1, 4, 3) for r in found[start::5]]:
        yield str(r["question_id"]), choice(r["question"], r["options"]), r["answer"]


def number(s):
    try:
        return float(re.sub(r"[^\d.\-]", "", s).rstrip("."))
    except ValueError:
        return None


def passes(text, task):
    """Whether the reply's code passes the task's tests, run in a sandbox."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if not blocks:
        return False
    code = max(blocks, key=len)
    if f"def {task['entry_point']}" not in code:
        code = task["prompt"] + code
    with tempfile.TemporaryDirectory() as d:
        d = str(Path(d).resolve())
        Path(d, "t.py").write_text(f"{task['prompt']}\n    pass\n\n{code}\n\n{task['test']}\n\ncheck({task['entry_point']})\n")
        try:
            run = subprocess.run(["/usr/bin/sandbox-exec", "-p", SANDBOX.format(d), sys.executable, "-I", "t.py"], cwd=d, timeout=30, capture_output=True)
        except subprocess.TimeoutExpired:
            return False
        return run.returncode == 0


def right(test, text, want):
    if test == "humaneval":
        return passes(text, want)
    value = r"[\s*_`$({\[]*(?:\\\\?(?:boxed|text|mathrm)\{[\s*$({\[]*)*(-?\$?\d[\d.,]*|[A-J]\b)"
    found = re.findall(r"answer[\s*_]*[:：]" + value, text, re.I)
    if not found:  # the last line in another language: "答案：C"
        found = re.findall(r"[:：]" + value + r"[^\w]*\Z", text)
    if not found:
        return False
    return number(found[-1]) == number(want) if test == "gsm8k" else found[-1].upper() == want


def ask(port, content, seed):
    body = {"model": "Hy4.1-flash", "messages": [{"role": "user", "content": content}], "max_tokens": MOST, "temperature": 0.9, "top_p": 1, "seed": seed}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        reply = json.load(r)
    c = reply["choices"][0]
    return c["message"].get("content") or "", c["finish_reason"], reply["usage"]["completion_tokens"]


TESTS = {f.__name__: f for f in (humaneval, gsm8k, mmlu_pro)}


def main():
    args = sys.argv[1:]
    first = None
    if "--first" in args:
        i = args.index("--first")
        first = int(args[i + 1])
        del args[i:i + 2]
    port, out = args[0], Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    for test in args[2:] or TESTS:
        path = out / f"{test}.jsonl"
        done = {json.loads(line)["id"]: json.loads(line) for line in path.read_text().splitlines()} if path.is_file() else {}
        with open(path, "a") as f:
            asked = list(TESTS[test]())[:first]
            for i, (name, content, want) in enumerate(asked):
                if name in done:
                    continue
                t = time.time()
                text, finish, tokens = ask(port, content, 1000 + i)
                row = {"id": name, "right": finish == "stop" and right(test, text, want), "finish": finish, "tokens": tokens, "seconds": round(time.time() - t, 1), "reply": text}
                done[name] = row
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
        done = {q[0]: done[q[0]] for q in asked}
        n = max(1, len(done))
        good, cut = sum(r["right"] for r in done.values()), sum(r["finish"] != "stop" for r in done.values())
        took, tokens = sum(r["seconds"] for r in done.values()), sum(r["tokens"] for r in done.values())
        print(f"{test}: {good}/{len(done)} = {100 * good / n:.1f} %, {cut} unfinished, {tokens / n:.0f} tokens and {took / n:.0f} s a question, {took / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
