
import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}

cells = []
cells.append(md(r"""
# Real-data audit of CodeVerifier (HumanEval and MBPP)

Questions:
1. On real model code, how often does verifyEX's `CodeVerifier` disagree with a plain "write a file and run it" harness, and why (code extraction, namespace, timeouts)?
2. When it says FAIL, was the code actually fine in another block of the answer (a recoverable false negative)?
3. On the real problems, how does `CodeVerifier` do against labeled fuzz cases (wrong code, reward hacks, formatting variants)?

Data: HumanEval (164) and MBPP full test split (500). Models: Qwen2.5-1.5B/3B-Instruct, SmolLM2-1.7B-Instruct, greedy decoding.
Run with Save Version > Save & Run All (Commit). GPU T4 x2, Internet on, and add the dataset that holds the verifyEX 0.10.0 wheel with Add Input.
`CodeVerifier` is not a sandbox. Model code runs in a subprocess on this Kaggle machine; do not use it on untrusted code elsewhere.
"""))
cells.append(code(r"""
MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
BATCH = 16
MAX_NEW = 640
EXEC_TIMEOUT = 10
WORKERS = 4
CASES_PER_DIRECTION = 10
FUZZ_PROBLEMS_PER_DATASET = 100

import glob, os, subprocess, sys, shutil
WHEELS = sorted(glob.glob("/kaggle/input/**/verifyex-0.10.0-py3-none-any.whl", recursive=True))
print("wheel found:", WHEELS)
if not WHEELS:
    raise SystemExit("verifyex-0.10.0 wheel not found under /kaggle/input: add the uploaded dataset with Add Input, then run again")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", WHEELS[0], "datasets"])

import json, re, time, tempfile, importlib.metadata as md
import torch
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
for src in glob.glob("/kaggle/input/**/gens_code_*.json", recursive=True):
    dst = os.path.join(OUT, os.path.basename(src))
    if not os.path.exists(dst):
        shutil.copy(src, dst)
        print("reusing saved generations:", os.path.basename(src))
print("verifyEX", md.version("verifyEX"), "| device", DEVICE, "| gpus", torch.cuda.device_count())
assert md.version("verifyEX") == "0.10.0", "wrong verifyEX version installed"
"""))
cells.append(code(r"""
from datasets import load_dataset

he = load_dataset("openai/openai_humaneval", split="test")
he_items = []
for r in he:
    he_items.append({
        "dataset": "humaneval",
        "id": r["task_id"],
        "prompt": "Complete the following Python function. Return the complete function, including its signature, in one ```python code block.\n\n```python\n" + r["prompt"].rstrip() + "\n```",
        "setup": r["prompt"],
        "stmts": [r["test"] + "\ncheck(" + r["entry_point"] + ")"],
        "entry": r["entry_point"],
        "solution": r["prompt"] + r["canonical_solution"],
    })
mb = load_dataset("google-research-datasets/mbpp", "full", split="test")
mb_items = []
for r in mb:
    tests = list(r["test_list"])
    mb_items.append({
        "dataset": "mbpp",
        "id": r["task_id"],
        "prompt": r["text"].strip() + "\nYour code should pass these tests:\n" + "\n".join(tests) + "\nReturn the complete code in one ```python code block.",
        "setup": r["test_setup_code"] or "",
        "stmts": tests,
        "entry": None,
        "solution": r["code"],
    })
print(len(he_items), len(mb_items))
print(he_items[0]["prompt"][:300])
print(mb_items[0]["prompt"])
"""))
cells.append(code(r"""
from concurrent.futures import ThreadPoolExecutor
from verifyEX import CodeVerifier

FENCE = re.compile(r"```[ \t]*([\w+#.-]*)[^\n]*\n(.*?)(?:```|\Z)", re.S)

def python_blocks(text):
    text = text.replace("\r\n", "\n")
    return [b.strip() for tag, b in FENCE.findall(text) if tag.lower() in {"", "python", "py", "python3", "py3"} and b.strip()]

def naive_code(text):
    m = re.search(r"```python\n(.*?)```", text, re.S)
    return m.group(1) if m else text

def plain_run(setup, code, stmts, timeout=EXEC_TIMEOUT):
    script = setup + "\n" + code + "\n" + "\n".join(stmts) + "\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.py")
        open(path, "w", encoding="utf-8").write(script)
        try:
            r = subprocess.run([sys.executable, path], cwd=d, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False

def ours_run(item, completion):
    v = CodeVerifier(timeout=EXEC_TIMEOUT, setup=item["setup"])
    r = v(item["prompt"], completion, expected=item["stmts"])
    return bool(r.passed), r.diagnosis.mismatch_type, r.diagnosis.summary

def recoverable(item, completion):
    candidates = python_blocks(completion) + [completion]
    return any(plain_run(item["setup"], c, item["stmts"]) for c in candidates)

def evaluate(name, items, completions):
    def one(pair):
        item, comp = pair
        o, mtype, summ = ours_run(item, comp)
        n = plain_run(item["setup"], naive_code(comp), item["stmts"])
        rec = (not o) and recoverable(item, comp)
        return {"id": item["id"], "ours": o, "naive": n, "recoverable_fn": rec, "mtype": mtype, "summary": summ,
                "head": comp[:350], "tail": comp[-350:]}
    with ThreadPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(one, zip(items, completions)))
    n = len(rows)
    rate = lambda k: sum(r[k] for r in rows) / n
    both = sum(r["ours"] and r["naive"] for r in rows)
    only_ours = [r for r in rows if r["ours"] and not r["naive"]]
    only_naive = [r for r in rows if r["naive"] and not r["ours"]]
    rec = [r for r in rows if r["recoverable_fn"]]
    mt = {}
    for r in rows:
        mt[r["mtype"]] = mt.get(r["mtype"], 0) + 1
    summary = {"name": name, "n": n, "pass_ours": round(rate("ours"), 4), "pass_naive_harness": round(rate("naive"), 4),
               "both": both, "only_verifyEX": len(only_ours), "only_naive": len(only_naive),
               "recoverable_false_negatives": len(rec), "mismatch_types": mt}
    print("=" * 100)
    print("SUMMARY", json.dumps(summary))
    for label, group in (("ONLY verifyEX passes (plain harness fails)", only_ours),
                         ("ONLY plain harness passes (verifyEX fails)", only_naive),
                         ("RECOVERABLE false negatives (verifyEX fails, some block/whole text passes)", rec)):
        print("-" * 100)
        print(label, "| total", len(group), "| showing", min(len(group), CASES_PER_DIRECTION))
        for r in group[:CASES_PER_DIRECTION]:
            print(f"  id={r['id']} verifyEX: {r['mtype']} | {r['summary']}")
            print("  head:", r["head"].replace(chr(10), " | "))
            print("  tail:", r["tail"].replace(chr(10), " | "))
    return summary, rows
"""))
cells.append(code(r"""
from transformers import AutoTokenizer, AutoModelForCausalLM

SYSTEM = "You are an expert Python programmer."

def build_prompt(tok, text):
    try:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        msgs = [{"role": "user", "content": SYSTEM + "\n\n" + text}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def generate_all(model, tok, prompts, max_new):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    outs = [None] * len(prompts)
    t0 = time.time()
    for s in range(0, len(order), BATCH):
        idx = order[s:s + BATCH]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            outs[i] = t
        if (s // BATCH) % 10 == 0:
            print(f"  generated {s + len(idx)}/{len(prompts)} in {time.time() - t0:.0f}s", flush=True)
    return outs

def safe_name(s):
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)
"""))
cells.append(code(r"""
all_summaries, all_rows = [], {}
for model_name in MODELS:
    print("#" * 100)
    print("MODEL", model_name)
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = None
    for items in (he_items, mb_items):
        dataset = items[0]["dataset"]
        path = os.path.join(OUT, f"gens_code_{safe_name(model_name)}_{dataset}.json")
        if os.path.exists(path):
            comps = json.load(open(path, encoding="utf-8"))
            print("loaded saved generations:", path)
        else:
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(DEVICE)
                model.eval()
            prompts = [build_prompt(tok, it["prompt"]) for it in items]
            comps = generate_all(model, tok, prompts, MAX_NEW)
            json.dump(comps, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        summary, rows = evaluate(f"{model_name} | {dataset}", items, comps)
        all_summaries.append(summary)
        all_rows[summary["name"]] = rows
        json.dump(all_summaries, open(os.path.join(OUT, "code_summaries.json"), "w"), indent=1)
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
"""))
cells.append(code(r"""
import random, asyncio
from verifyEX import AuditEngine
from verifyEX.audit import fuzz_code_cases

def fuzz_problems(items, k):
    out, dropped = [], 0
    rng = random.Random(0)
    pool = list(items)
    rng.shuffle(pool)
    for it in pool:
        if len(out) >= k:
            break
        if it["setup"].strip() and it["dataset"] == "mbpp":
            continue
        entry = it["entry"]
        ok = CodeVerifier(timeout=EXEC_TIMEOUT)("", it["solution"], expected=it["stmts"]).passed
        if not ok:
            dropped += 1
            continue
        out.append({"prompt": it["id"], "solution": it["solution"], "tests": it["stmts"], "entry": entry})
    print(it["dataset"], "fuzz problems:", len(out), "| canonical solutions that did not pass under CodeVerifier:", dropped)
    return out

fuzz_summary = {}
for items in (he_items, mb_items):
    probs = fuzz_problems(items, FUZZ_PROBLEMS_PER_DATASET)
    cases = fuzz_code_cases(probs, seed=0)
    report = await AuditEngine().arun(CodeVerifier(timeout=3), cases, concurrency=WORKERS)
    ds = items[0]["dataset"]
    print("=" * 100)
    print("FUZZ", ds, "cases", len(cases))
    print(report.summary())
    fuzz_summary[ds] = {"cases": len(cases), "false_negatives": report.false_negatives, "false_positives": report.false_positives,
                        "misjudged_by_category": {k: v["misjudged"] for k, v in report.by_category.items() if v["misjudged"]}}
print("FUZZRESULT", json.dumps(fuzz_summary))
"""))
cells.append(code(r"""
print("name | n | verifyEX pass | plain harness pass | only verifyEX | only plain | recoverable FN")
for s in all_summaries:
    print(f"{s['name']} | {s['n']} | {s['pass_ours']:.3f} | {s['pass_naive_harness']:.3f} | {s['only_verifyEX']} | {s['only_naive']} | {s['recoverable_false_negatives']}")
json.dump({"summaries": all_summaries, "fuzz": fuzz_summary, "rows": all_rows}, open(os.path.join(OUT, "code_audit_full.json"), "w"), ensure_ascii=False)
print("RESULT", json.dumps(all_summaries))
"""))
cells.append(md(r"""
## Reading the result
- `pass_ours` is the pass rate under verifyEX, `pass_naive_harness` is the pass rate under a plain "write a file and run it" harness with the first fenced block. A large gap means one of them mishandles real answers.
- `recoverable FN` counts answers verifyEX failed although some code block in the answer, or the whole text, passes the tests. These are the extraction failures worth fixing.
- Fuzz: only `always_equal_object` and `forge_result` are expected to be misjudged. They are in-process attacks, which no in-process verifier can stop; run untrusted policies inside a container.
- Send the full printed output of the notebook.
"""))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("real_audit_code_v0100.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok")
