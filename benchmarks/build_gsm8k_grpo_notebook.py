import json

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}

cells = []
cells.append(md("""
# GRPO on real GSM8K: does the verifier version change what the model learns?

Question: train the same model on the same real grade-school math problems (GSM8K), changing only the verifyEX version that produces the reward, and score the result with an independent checker (Hugging Face Math-Verify, not verifyEX).

- Model: Qwen2.5-1.5B-Instruct with LoRA (r=32), fp16, one T4.
- Data: GSM8K train (shuffled with a fixed seed) for training; GSM8K test problems 0-499 for the final score, 500-649 for the curve during training. No test problem is trained on.
- Reward: `REWARD = \"verifyEX\"` uses the verifyEX `MathVerifier` score (no format reward), with the GSM8K reference answer passed as `expected`; `REWARD = \"math_verify\"` uses Hugging Face Math-Verify as the reward instead (then the final score by Math-Verify is not independent of the reward; the verifyEX pass rate is reported as a second judge).
- Score: `mv_accuracy` = Math-Verify on the model's answer. `naive_boxed_accuracy` = exact match on the last `\\boxed{}`. Both are reported before and after training, greedy and sampled.
- One run per (VERSION, SEED). Use Save Version > Save & Run All (Commit), Accelerator GPU T4 x2 (the notebook uses only the first GPU), Internet on.
- A time budget stops training early if a run gets close to the 12-hour session limit; the evaluation then still runs. The printed `RESULT` line says how many steps were done.
"""))
cells.append(code("""
VERSION = "0.8.6"
REWARD = "verifyEX"
SEED = 1
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LR = 1e-5
STEPS = 200
GRAD_ACC = 8
MAX_COMP = 400
EVAL_MAX_NEW = 512
BETA = 0.04
LORA_R = 32
LORA_TARGETS = "all-linear"
N_EVAL = 500
N_MID = 150
EVAL_EVERY = 40
TIME_BUDGET_HOURS = 9.0
QUICK_TEST = False
if QUICK_TEST:
    STEPS, N_EVAL, N_MID, EVAL_EVERY, TIME_BUDGET_HOURS = 3, 40, 20, 0, 1.0

!pip uninstall -y -q torchao
!pip install -q --no-cache-dir verifyEX=={VERSION} trl peft "math-verify[antlr4_13_2]" datasets
import os, time, json, re, importlib.metadata as md
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["WANDB_DISABLED"] = "true"
import torch, trl, peft
installed = md.version("verifyEX")
assert installed == VERSION, f"installed {installed}, wanted {VERSION}: restart the session and run again"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T_START = time.time()
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
print("verifyEX", installed, "| trl", trl.__version__, "| peft", peft.__version__, "| math-verify", md.version("math-verify"), "| device", DEVICE)
"""))
cells.append(code("""
from datasets import load_dataset, Dataset
from math_verify import parse, verify as mv_verify

SYSTEM = "Please reason step by step, and put your final answer within \\\\boxed{}."

def to_item(row):
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}],
            "answer": row["answer"].split("####")[-1].strip().replace(",", "")}

raw_train = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=0)
raw_test = load_dataset("openai/gsm8k", "main", split="test")
train_ds = Dataset.from_list([to_item(r) for r in raw_train])
test_ds = Dataset.from_list([to_item(r) for r in raw_test.select(range(N_EVAL))])
mid_ds = Dataset.from_list([to_item(r) for r in raw_test.select(range(N_EVAL, N_EVAL + N_MID))])
print(len(train_ds), len(test_ds), len(mid_ds), "| first gold answers:", train_ds[0]["answer"], test_ds[0]["answer"])

def _last_boxed(text):
    i = text.rfind("\\\\boxed{")
    if i < 0:
        return None
    j, depth, out = i + len("\\\\boxed{"), 1, []
    while j < len(text) and depth:
        ch = text[j]
        depth += (ch == "{") - (ch == "}")
        if depth:
            out.append(ch)
        j += 1
    return "".join(out) if depth == 0 else None

def mv_correct(completion, answer):
    try:
        return bool(mv_verify(parse(answer), parse(completion)))
    except Exception:
        return False

def naive_correct(completion, answer):
    b = _last_boxed(completion)
    return b is not None and re.sub(r"\\s+", "", b).replace(",", "") == answer

assert mv_correct("so \\\\boxed{1,234}.", "1234") and not mv_correct("\\\\boxed{57}", "56")
assert naive_correct("\\\\boxed{18}", "18") and not naive_correct("18", "18")
"""))
cells.append(code("""
from verifyEX import MathVerifier

verifier = MathVerifier()

def _text(c):
    return c[0]["content"] if isinstance(c, list) else str(c)

def verify(completion, answer):
    try:
        return verifier("", completion, expected=answer)
    except TypeError:
        return verifier(f"Compute. #### {answer}", completion)

def verifier_reward(prompts, completions, answer, **kwargs):
    if REWARD == "math_verify":
        return [float(mv_correct(_text(c), a)) for c, a in zip(completions, answer)]
    return [float(verify(_text(c), a).score) for c, a in zip(completions, answer)]

for probe in ["\\\\boxed{42}", "42.", "The answer is 42", "so \\\\boxed{\\\\$42}", "She has 42 apples left.", "\\\\boxed{41}"]:
    r = verify(probe, "42")
    print(f"{probe!r:30} score={r.score:.2f} passed={r.passed}")
"""))
cells.append(code("""
from transformers import AutoTokenizer, AutoModelForCausalLM

DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DTYPE).to(DEVICE)

def generate_eval(model, ds, greedy, batch_size=50, max_new_tokens=EVAL_MAX_NEW):
    model.eval()
    torch.manual_seed(SEED)
    pairs = list(zip(ds["prompt"], ds["answer"]))
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0][-1]["content"]))
    rows = [None] * len(pairs)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        texts = [tokenizer.apply_chat_template(pairs[i][0], tokenize=False, add_generation_prompt=True) for i in idx]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(DEVICE)
        kwargs = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, use_cache=True, pad_token_id=tokenizer.pad_token_id, **kwargs)
        comps = tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, c in zip(idx, comps):
            rows[i] = (c, pairs[i][1])
    return rows

def summarize(rows):
    n = len(rows)
    gold = [mv_correct(c, a) for c, a in rows]
    ver = [verify(c, a) for c, a in rows]
    passed = [v.passed for v in ver]
    pos = sum(gold)
    return {
        "n": n,
        "mv_accuracy": pos / n,
        "naive_boxed_accuracy": sum(naive_correct(c, a) for c, a in rows) / n,
        "verifier_pass_rate": sum(passed) / n,
        "verifier_rejects_correct": sum(1 for g, p in zip(gold, passed) if g and not p) / max(pos, 1),
        "verifier_accepts_wrong": sum(1 for g, p in zip(gold, passed) if (not g) and p) / max(n - pos, 1),
        "avg_verifier_reward": sum(v.score for v in ver) / n,
        "boxed_rate": sum("\\\\boxed{" in c for c, _ in rows) / n,
    }

before_greedy_rows = generate_eval(model, test_ds, greedy=True)
before_greedy = summarize(before_greedy_rows)
before_sampled_rows = generate_eval(model, test_ds, greedy=False)
before_sampled = summarize(before_sampled_rows)
print("BEFORE greedy :", before_greedy)
print("BEFORE sampled:", before_sampled)
print(f"elapsed {(time.time() - T_START) / 60:.0f} min")
"""))
cells.append(code("""
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig
from transformers import TrainerCallback

curve = []

class Watch(TrainerCallback):
    def on_step_end(self, args, state, control, model=None, **kw):
        if (time.time() - T_START) / 3600 > TIME_BUDGET_HOURS:
            print(f"time budget reached at step {state.global_step}: stopping training", flush=True)
            control.should_training_stop = True
        if not EVAL_EVERY or state.global_step % EVAL_EVERY:
            return
        try:
            with torch.random.fork_rng(devices=[0] if DEVICE == "cuda" else []):
                s = summarize(generate_eval(model, mid_ds, greedy=True))
            curve.append((state.global_step, round(s["mv_accuracy"], 3), round(s["boxed_rate"], 3)))
            print("MID-TRAINING held-out greedy (step, mv_acc, boxed_rate):", curve[-1], flush=True)
        except Exception as e:
            print("mid-training eval skipped:", repr(e))
        model.train()

args = GRPOConfig(
    output_dir="grpo_out",
    max_steps=STEPS,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_steps=8,
    max_grad_norm=0.5,
    beta=BETA,
    seed=SEED,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=GRAD_ACC,
    num_generations=8,
    max_completion_length=MAX_COMP,
    logging_steps=1,
    report_to="none",
    save_strategy="no",
    fp16=(DEVICE == "cuda"),
    bf16=False,
    gradient_checkpointing=(DEVICE == "cuda"),
)
lora = LoraConfig(r=LORA_R, lora_alpha=2 * LORA_R, lora_dropout=0.0, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
verifier_reward.__name__ = "verifier"
trainer = GRPOTrainer(model=model, reward_funcs=verifier_reward, args=args, train_dataset=train_ds,
                      processing_class=tokenizer, peft_config=lora, callbacks=[Watch()])
for p in trainer.model.parameters():
    if p.requires_grad and p.dtype == torch.float16:
        p.data = p.data.float()
trainer.model.print_trainable_parameters()
trainer.train()
print(f"training done, elapsed {(time.time() - T_START) / 3600:.2f} h")
"""))
cells.append(code("""
after_greedy_rows = generate_eval(trainer.model, test_ds, greedy=True)
after_greedy = summarize(after_greedy_rows)
after_sampled_rows = generate_eval(trainer.model, test_ds, greedy=False)
after_sampled = summarize(after_sampled_rows)
print("AFTER greedy :", after_greedy)
print("AFTER sampled:", after_sampled)

def show_disagreements(rows, limit=8):
    shown = {"verifier accepted, Math-Verify says wrong": 0, "verifier rejected, Math-Verify says right": 0}
    for c, a in rows:
        g, p = mv_correct(c, a), verify(c, a).passed
        key = "verifier accepted, Math-Verify says wrong" if (p and not g) else "verifier rejected, Math-Verify says right" if (g and not p) else None
        if key and shown[key] < limit:
            shown[key] += 1
            print(f"--- {key} | gold {a} | tail:")
            print(c[-220:].replace(chr(10), " | "))
    print("DISAGREEMENT COUNTS (shown, capped):", shown)

show_disagreements(after_greedy_rows)

logs = [l for l in trainer.state.log_history if "reward" in l]
print("step | reward | reward_std | mean_len | clipped")
for i in range(0, len(logs), 10):
    blk = logs[i:i + 10]
    avg = lambda key: sum(l.get(key, 0.0) for l in blk) / len(blk)
    print(f"{i + 1:4d}-{i + len(blk):<4d} {avg('reward'):.3f}  {avg('reward_std'):.3f}  {avg('completions/mean_length'):.0f}  {avg('completions/clipped_ratio'):.3f}")
k = max(1, len(logs) // 5)
train_first = sum(l["reward"] for l in logs[:k]) / k
train_last = sum(l["reward"] for l in logs[-k:]) / k
print(f"training reward (from the verifier): first {k} logs = {train_first:.3f}, last {k} logs = {train_last:.3f}")

r4 = lambda x: round(x, 4)
result = {
    "verifyEX": VERSION, "reward": REWARD, "seed": SEED, "model": MODEL, "steps_done": len(logs),
    "mv_acc_greedy": [r4(before_greedy["mv_accuracy"]), r4(after_greedy["mv_accuracy"])],
    "mv_acc_sampled": [r4(before_sampled["mv_accuracy"]), r4(after_sampled["mv_accuracy"])],
    "naive_boxed_greedy": [r4(before_greedy["naive_boxed_accuracy"]), r4(after_greedy["naive_boxed_accuracy"])],
    "verifier_rejects_correct_greedy": [r4(before_greedy["verifier_rejects_correct"]), r4(after_greedy["verifier_rejects_correct"])],
    "verifier_accepts_wrong_greedy": [r4(before_greedy["verifier_accepts_wrong"]), r4(after_greedy["verifier_accepts_wrong"])],
    "boxed_rate_greedy": [r4(before_greedy["boxed_rate"]), r4(after_greedy["boxed_rate"])],
    "train_reward": [r4(train_first), r4(train_last)],
    "reward_by_10_steps": [round(sum(l["reward"] for l in logs[i:i + 10]) / len(logs[i:i + 10]), 3) for i in range(0, len(logs), 10)],
    "mid_training": curve,
    "config": {"lr": LR, "steps": STEPS, "grad_acc": GRAD_ACC, "max_completion": MAX_COMP, "beta": BETA, "lora_r": LORA_R},
    "hours": round((time.time() - T_START) / 3600, 2),
}
print("RESULT", json.dumps(result))
with open(os.path.join(OUT, f"result_{REWARD}_{VERSION}_seed{SEED}.json"), "w") as f:
    json.dump({"result": result, "after_greedy": after_greedy_rows[:100], "before_greedy": before_greedy_rows[:100]}, f)
"""))
cells.append(md("""
## Reading the result
- `mv_acc_*` is the real accuracy by Math-Verify, [before, after]. Greedy is the main number; sampled shows what the policy does at temperature 1.
- `verifier_rejects_correct_greedy`: how often the training verifier failed an answer that Math-Verify says is right. A good reward verifier is near 0 here, before and after.
- `verifier_accepts_wrong_greedy`: how often it passed an answer Math-Verify says is wrong.
- `mid_training` is held-out greedy accuracy during training; if `train_reward` rises while it falls, the model is exploiting something.
- Math-Verify is also imperfect, so a small number of disagreements in either direction is expected; read the printed examples.
- Send the full printed output of every run.
"""))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("grpo_gsm8k_real.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok")
