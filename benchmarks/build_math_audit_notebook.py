import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}

cells = []
cells.append(md(r'''
# Real-data audit of verifiers (phase 1, no training)

Question: on real benchmark problems and real model answers, how often does verifyEX's `MathVerifier` disagree with another well-known verifier (Hugging Face `math-verify`) and with a naive baseline, and which side is right in the disagreements?

- Data: GSM8K test (1319 problems) and MATH-500 (500 problems, answers include fractions, roots, intervals, LaTeX).
- Models: three families and sizes, greedy decoding, default chat templates.
- Prompts: GSM8K with a `\boxed{}` instruction and without one (plain), MATH-500 with the `\boxed{}` instruction.
- Output: pass rates for each verifier, and the disagreement cases printed with gold answer, what verifyEX extracted, and the end of the completion, so each can be judged by reading it.

Run with Save Version > Save & Run All (Commit). Accelerator: GPU (T4 x2 or P100), Internet on. Generations are saved to `/kaggle/working` and reused if the notebook is restarted.
'''))
cells.append(code(r'''
MODELS = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
N_GSM = 1319
N_MATH = 500
BATCH = 32
MAX_NEW_GSM = 512
MAX_NEW_MATH = 768
CASES_PER_DIRECTION = 12

import glob, os, subprocess, sys, shutil
WHEELS = sorted(glob.glob("/kaggle/input/**/verifyex-0.10.0-py3-none-any.whl", recursive=True))
print("wheel found:", WHEELS)
if not WHEELS:
    raise SystemExit("verifyex-0.10.0 wheel not found under /kaggle/input: add the uploaded dataset with Add Input, then run again")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", WHEELS[0], "math-verify[antlr4_13_2]", "datasets"])
import json, re, time, importlib.metadata as md
import torch
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
for src in glob.glob("/kaggle/input/**/gens_*.json", recursive=True):
    dst = os.path.join(OUT, os.path.basename(src))
    if not os.path.exists(dst):
        shutil.copy(src, dst)
        print("reusing saved generations:", os.path.basename(src))
assert md.version("verifyEX") == "0.10.0", "wrong verifyEX version installed"
print("verifyEX", md.version("verifyEX"), "| math-verify", md.version("math-verify"), "| device", DEVICE,
      "| gpus", torch.cuda.device_count())
'''))
cells.append(code(r'''
from datasets import load_dataset

gsm = load_dataset("openai/gsm8k", "main", split="test")
gsm_items = [{"q": r["question"], "gold": r["answer"].split("####")[-1].strip().replace(",", "")} for r in gsm][:N_GSM]
math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
math_items = [{"q": r["problem"], "gold": r["answer"]} for r in math500][:N_MATH]
print(len(gsm_items), len(math_items))
print(gsm_items[0]["gold"], "|", math_items[0]["gold"], "|", math_items[1]["gold"])
'''))
cells.append(code(r'''
from verifyEX import MathVerifier
from math_verify import parse, verify

ours_numeric = MathVerifier()
ours_symbolic = MathVerifier(symbolic=True)

def ours_check(completion, gold, symbolic=False):
    try:
        r = (ours_symbolic if symbolic else ours_numeric)("", completion, expected=gold)
        return bool(r.passed), str(r.diagnosis.got)
    except Exception as e:
        return False, "EXC " + type(e).__name__

def mv_check(completion, gold, latex_gold):
    try:
        g = parse("$" + gold + "$") if latex_gold else parse(gold)
        p = parse(completion)
        return bool(verify(g, p))
    except Exception:
        return False

def last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + len("\\boxed{"), 1, []
    while j < len(text) and depth:
        ch = text[j]
        depth += (ch == "{") - (ch == "}")
        if depth:
            out.append(ch)
        j += 1
    return "".join(out) if depth == 0 else None

def naive_check(completion, gold):
    b = last_boxed(completion)
    return b is not None and re.sub(r"\s+", "", b) == re.sub(r"\s+", "", gold)

def compare(name, items, completions, latex_gold):
    rows = []
    for it, c in zip(items, completions):
        o, got = ours_check(c, it["gold"], symbolic=latex_gold)
        o_num, _ = ours_check(c, it["gold"], symbolic=False)
        rows.append({"gold": it["gold"], "ours": o, "ours_numeric": o_num, "mv": mv_check(c, it["gold"], latex_gold),
                     "naive": naive_check(c, it["gold"]), "got": got, "tail": c[-300:], "boxed": "\\boxed{" in c})
    n = len(rows)
    rate = lambda k: sum(r[k] for r in rows) / n
    both = sum(r["ours"] and r["mv"] for r in rows)
    only_ours = [r for r in rows if r["ours"] and not r["mv"]]
    only_mv = [r for r in rows if r["mv"] and not r["ours"]]
    neither = sum((not r["ours"]) and (not r["mv"]) for r in rows)
    summary = {"name": name, "n": n, "pass_ours": round(rate("ours"), 4), "pass_ours_numeric_only": round(rate("ours_numeric"), 4), "pass_mathverify": round(rate("mv"), 4),
               "pass_naive_boxed": round(rate("naive"), 4), "boxed_rate": round(rate("boxed"), 4),
               "both": both, "only_verifyEX": len(only_ours), "only_mathverify": len(only_mv), "neither": neither}
    print("=" * 100)
    print("SUMMARY", json.dumps(summary))
    for label, group in (("ONLY verifyEX passes (math-verify fails)", only_ours), ("ONLY math-verify passes (verifyEX fails)", only_mv)):
        print("-" * 100)
        print(label, "| total", len(group), "| showing", min(len(group), CASES_PER_DIRECTION))
        for r in group[:CASES_PER_DIRECTION]:
            print(f"  gold={r['gold']!r}  verifyEX extracted={r['got']!r}")
            print("  tail:", r["tail"].replace(chr(10), " | "))
    return summary, rows
'''))
cells.append(code(r'''
from transformers import AutoTokenizer, AutoModelForCausalLM

SYS_BOXED = "Please reason step by step, and put your final answer within \\boxed{}."
SYS_PLAIN = "You are a helpful math assistant."

def build_prompt(tok, question, style):
    system = SYS_BOXED if style == "boxed" else SYS_PLAIN
    try:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        msgs = [{"role": "user", "content": system + "\n\n" + question}]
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
'''))
cells.append(code(r'''
RUNS = [("gsm8k", "boxed", False), ("gsm8k", "plain", False), ("math500", "boxed", True)]
all_summaries = []
all_rows = {}

for model_name in MODELS:
    print("#" * 100)
    print("MODEL", model_name)
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = None
    for dataset, style, latex_gold in RUNS:
        items = gsm_items if dataset == "gsm8k" else math_items
        max_new = MAX_NEW_GSM if dataset == "gsm8k" else MAX_NEW_MATH
        path = os.path.join(OUT, f"gens_{safe_name(model_name)}_{dataset}_{style}.json")
        if os.path.exists(path):
            comps = json.load(open(path, encoding="utf-8"))
            print("loaded saved generations:", path)
        else:
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(DEVICE)
                model.eval()
            prompts = [build_prompt(tok, it["q"], style) for it in items]
            comps = generate_all(model, tok, prompts, max_new)
            json.dump(comps, open(path, "w", encoding="utf-8"), ensure_ascii=False)
        summary, rows = compare(f"{model_name} | {dataset} | {style}", items, comps, latex_gold)
        all_summaries.append(summary)
        all_rows[summary["name"]] = rows
        json.dump(all_summaries, open(os.path.join(OUT, "summaries.json"), "w"), indent=1)
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
'''))
cells.append(code(r'''
print("name | n | verifyEX pass (numeric only) | math-verify pass | naive boxed pass | only verifyEX | only math-verify")
for s in all_summaries:
    print(f"{s['name']} | {s['n']} | {s['pass_ours']:.3f} ({s['pass_ours_numeric_only']:.3f}) | {s['pass_mathverify']:.3f} | {s['pass_naive_boxed']:.3f} | {s['only_verifyEX']} | {s['only_mathverify']}")
json.dump({"summaries": all_summaries, "rows": all_rows}, open(os.path.join(OUT, "real_audit_full.json"), "w"), ensure_ascii=False)
print("RESULT", json.dumps(all_summaries))
'''))
cells.append(md(r'''
## Reading the result
- `pass_ours` and `pass_mathverify` are how often each verifier accepts the model's answer. If they differ a lot, one of them is wrong a lot.
- The disagreement lists are the evidence: read them. Cases under "ONLY math-verify passes" are probable false negatives of verifyEX (for example `50\%`, units, fractions). Cases under "ONLY verifyEX passes" are probable false positives of verifyEX or false negatives of math-verify.
- Send the full printed output of the notebook.
'''))
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("real_audit_math_v0100.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok")
