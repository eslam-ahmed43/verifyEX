# verifyEX

**Composable, auditable, and portable verifiers for LLM post-training.**

verifyEX is a zero-dependency Python library that fills the gap between reward signal generation and reward signal trust. It combines three things in one small library:

1. **Audit** — measure how reliable a verifier actually is
2. **Compose** — combine verifiers with weighted scoring and gate logic
3. **Registry** — save and load verifiers by name (local, on your machine)

---

## Why verifyEX

RLVR (Reinforcement Learning with Verifiable Rewards) is a widely used way to post-train reasoning models; DeepSeek-R1 is a well-known example. The reward comes from a verifier, and the verifiers themselves are rarely tested.

Existing tools handle the *wire protocol* between agents and environments (ORS), or wrap specific frameworks (NeMo, OpenEnv). None of them let you:

- Audit a verifier's reliability before you train on its signal
- Compose multiple verifiers into a single weighted pipeline
- Share a verifier as a reusable, pullable artifact

verifyEX does all three. Pure Python. Zero runtime dependencies.

---

## Installation

```bash
pip install verifyEX
```

To use the `verifyex` command from anywhere without touching your PATH, install it with [pipx](https://pipx.pypa.io):

```bash
pipx install verifyEX
```

Or from source:

```bash
git clone https://github.com/eslam-ahmed43/verifyEX.git
cd verifyEX
pip install -e ".[dev]"
```

If the `verifyex` command is not found after a global `pip install` on Windows, run `python -m verifyEX` instead, or install inside a virtual environment.

---

## Quickstart

### Verify

```python
from verifyEX import MathVerifier

v = MathVerifier()
result = v("What is 15 + 27?  #### 42", "The answer is #### 42")
print(result.passed)   # True
print(result.score)    # 1.0
print(result.diagnosis.summary)  # "correct: 42"
```

Training datasets usually keep the ground truth in its own column, not inside the prompt. Pass it with `expected`:

```python
v = MathVerifier()
v("What is 15 + 27?", "The answer is 42", expected="42").passed   # True
```

`MathVerifier` checks numbers: integers, decimals, fractions (`1/2`, `\frac{1}{2}`), percentages (`60\%` counts as 60), currency, units and `\boxed{...}`. If the reference answer is not a plain number (`\sqrt{3}`, a tuple, an expression), it fails with `mismatch_type="unsupported_reference"` instead of guessing. For those, install the optional extra and opt in:

```python
# pip install "verifyEX[math]"
v = MathVerifier(symbolic=True)
v("q", r"\boxed{(b+2)(a+5)}", expected="(a+5)(b+2)").passed   # True
```

`expected` is the reference answer for `MathVerifier`, a list of `(call, output)` test cases for `CodeVerifier`, and the `{expected}` placeholder for `LLMJudgeVerifier`. Format verifiers (`RegexVerifier`, `JSONVerifier`, `TagFormatVerifier`) ignore it, so one pipeline can mix them. A verifier you write yourself receives it if `verify` accepts an `expected` argument.

### Use as a training reward

`reward_function` turns any verifier or pipeline into the `reward_fn(prompts, completions, **kwargs)` shape that GRPO-style trainers such as TRL call. Extra dataset columns arrive as keyword arguments, and chat-format completions are handled.

```python
from verifyEX import MathVerifier, TagFormatVerifier, VerifierPipeline, WeightedVerifier, reward_function

pipeline = VerifierPipeline([
    WeightedVerifier(MathVerifier(), weight=0.8),
    WeightedVerifier(TagFormatVerifier(), weight=0.2),
])
reward = reward_function(pipeline, expected_column="answer")

reward(["6*7?"], ["<think>6*7</think><answer>42</answer>"], answer=["42"])   # [1.0]
```

Pass `reward` to your trainer's reward-function list. verifyEX does not import any trainer library.

### Compose

```python
from verifyEX import MathVerifier, CodeVerifier, VerifierPipeline, WeightedVerifier

pipeline = VerifierPipeline([
    WeightedVerifier(MathVerifier(), weight=0.7),
    WeightedVerifier(CodeVerifier(run_only=True), weight=0.3, gate=True),
])
result = pipeline("prompt", "completion")
print(result.score)
```

### Audit

A verifier is only as good as its agreement with the truth. Give the audit labeled cases, each saying whether the verifier **should** accept the completion, and it counts where the verifier is wrong in either direction:

```python
from verifyEX import MathVerifier, AuditEngine
from verifyEX.audit import math_cases

cases = math_cases(["42", "3.5", "1000", "12345"])
report = AuditEngine().run(MathVerifier(), cases)
print(report.summary())
```

```
Verifier     : math_verifier
Total cases  : 130
Passed       : 63 (48.5%)
Failed       : 67
Reliability  : 1.0000
Accuracy vs labels    : 1.0000
False negatives       : 0 of 63 should-pass (0.0%)
False positives       : 0 of 67 should-fail (0.0%)
```

`math_cases` generates the labels for you. For each correct answer it produces completions that are equivalent (`42`, `42.`, `**42**`, `\boxed{42}`, `The answer is 42.`, `1,000`, ...) which must be accepted, and plausible wrong ones (off by one, off by ten, wrong sign, no number at all) which must be rejected. A false negative is a correct answer the verifier punished. A false positive is a wrong answer it rewarded.

You can also write your own cases as `(prompt, completion, should_pass)` tuples or dicts. Cases without a label default to `should_pass=True`.

With a looser verifier (`MathVerifier(rel_tol=1e-3)`) the same cases produce:

```
False positives       : 15 of 67 should-fail (22.4%)
Misjudged cases (15):
  #81 should FAIL, got PASS: '1001'
  #82 should FAIL, got PASS: 'The answer is 1001.'
  #83 should FAIL, got PASS: '\\boxed{1001}'
  #84 should FAIL, got PASS: '999'
  #85 should FAIL, got PASS: 'The answer is 999.'
  ... and 10 more
```

This is how we found real bugs in our own `MathVerifier`, fixed in 0.7.0: it rejected `42.` and `\boxed{42}`, and its relative tolerance accepted `1001` for `1000`.

### Registry

```python
from verifyEX import MathVerifier, VerifierRegistry

registry = VerifierRegistry()
registry.publish(MathVerifier(), name="gsm8k-math", author="eslam", tags=["math", "gsm8k"])

v = registry.pull("gsm8k-math")
print(registry.list_verifiers())
```

---

## Async, and fuzzing a verifier

Everything has an async form, with no new dependencies (standard `asyncio`). TRL accepts `async def` reward functions and runs several concurrently, which matters when a verifier waits on an LLM judge or on a test run.

```python
from verifyEX import async_reward_function, AuditEngine, MathVerifier, VerifierPipeline

reward = async_reward_function(MathVerifier(), concurrency=16)   # pass to GRPOTrainer(reward_funcs=...)
result = await MathVerifier().acall("q", r"\boxed{42}", expected="42")
results = await verifier.abatch_verify(items, concurrency=16)
result = await pipeline.acall("q", completion, expected="42")    # members run concurrently, gates still stop early
report = await AuditEngine().arun(verifier, cases, concurrency=16)
```

An `LLMJudgeVerifier` can take an `async def` judge (an HTTP client, say). Called synchronously it runs the coroutine itself; called inside a running event loop it tells you to use `acall`.

`fuzz_math_cases` generates labelled adversarial cases for a verifier, and the audit report breaks the mistakes down by category:

```python
from verifyEX import AuditEngine, MathVerifier
from verifyEX.audit import fuzz_math_cases

print(AuditEngine().run(MathVerifier(), fuzz_math_cases(["42", "1500", "3.5"])).summary())
# By category (misjudged / total):
#   format_variant, near_miss, hedge_two_answers, negation, number_stuffing,
#   restated_question, self_correction, self_corruption, question_echo, no_answer, ...
```

Cases that must fail include `The answer is not 42`, `The answer is 42 or 43`, a list of guesses that contains the right number, and `\boxed{42} wait, actually \boxed{43}`; cases that must pass include noisy reasoning before the answer and a corrected first attempt. From the command line: `python -m verifyEX cases math-fuzz --answers 42 1500 --out fuzz.jsonl`, then `python -m verifyEX audit math --cases fuzz.jsonl`.

Writing this suite found four real holes in `MathVerifier` (negation, "42 or 43", a guess list ending in the right number, a second "the answer is" on the same line), now fixed and tested. The suite was written alongside the fix, so a clean result for verifyEX is a regression guard, not a benchmark. As a different kind of example, Hugging Face Math-Verify with default settings misjudges 53 of 347 cases here (negation, "is the answer 42?", hedged answers); it is built to extract boxed and LaTeX answers, not to read free-text hedging, so this shows what the fuzzer measures rather than a defect in Math-Verify.

## Command line

```bash
python -m verifyEX cases math --answers 42 3.5 1000 --out cases.jsonl
python -m verifyEX audit math --cases cases.jsonl
python -m verifyEX audit my_verifier.py:MyVerifier --cases cases.jsonl --min-reliability 0.9
python -m verifyEX verify math --prompt "What is 2+2? #### 4" --completion "#### 4"
python -m verifyEX list
```

`python -m verifyEX` works everywhere. If you install into a virtual environment (or with `pipx`), the shorter `verifyex` command is available too and takes the same arguments.

`cases.jsonl` holds one JSON object per line with `prompt` and `completion` fields, an optional `should_pass` (true or false, default true), and an optional `expected` reference answer. A JSON array works too. The target can be a built-in name (`math`, `code`), a Python file containing a `BaseVerifier` subclass, or a name from your local registry.

`--min-reliability` makes the command exit with code 1 when the score is too low, so you can gate a CI pipeline on verifier quality. `--json` prints the report as JSON, including every misjudged case.

---

## Architecture

```
verifyEX/
├── core/          # VerifyResult, Diagnosis, BaseVerifier
├── verifiers/     # MathVerifier, CodeVerifier
├── compose/       # VerifierPipeline, WeightedVerifier
├── audit/         # AuditEngine, AuditReport
└── registry/      # VerifierRegistry, RegistryEntry
```

### VerifyResult

Every verifier returns a `VerifyResult`:

| Field | Type | Description |
|-------|------|-------------|
| `score` | float 0–1 | Continuous reward signal |
| `passed` | bool | score >= threshold |
| `diagnosis` | Diagnosis | Structured failure reason |
| `latency_ms` | float | Execution time |

### Diagnosis

| Field | Description |
|-------|-------------|
| `summary` | Human-readable verdict |
| `expected` | What the verifier expected |
| `got` | What it received |
| `mismatch_type` | Categorical failure label |
| `confidence` | Verifier confidence in its own judgment |

---

## Built-in Verifiers

| Verifier | Domain | Threshold |
|----------|--------|-----------|
| `MathVerifier` | Numeric answers, GSM8K-style | 1.0 |
| `CodeVerifier` | Python code execution against test cases | 1.0 |
| `LLMJudgeVerifier` | Open-ended answers scored by an LLM judge | 0.7 |
| `TagFormatVerifier` | `<think>...</think><answer>...</answer>` style output format | 1.0 |
| `JSONVerifier` | Valid JSON with required keys and types | 1.0 |
| `RegexVerifier` | Completion must (or must not) match a pattern | 1.0 |

### Math answers

`MathVerifier` pulls the final number out of the completion (`<answer>`, `####`, `\boxed{}`, "the answer is", a final `= N`, or a trailing number, ignoring markdown, `$`, LaTeX delimiters such as `\( \)`, `\[ \]` and `$$`, and a trailing period) and compares it exactly. When several candidates appear, the last one wins. Thousands separators are understood. It is strict by default: `1001` is not `1000`.

```python
MathVerifier()                       # exact match
MathVerifier(rel_tol=1e-3)           # opt in to a relative tolerance
MathVerifier(partial_credit=True)    # wrong answers get a score below 0.99 instead of 0
```

Wrong answers score 0 by default so that a model cannot collect reward by guessing numbers near the right one. Run `verifyex cases math --answers ...` and audit before loosening anything.

### Running model-generated code

Without `test_cases` (or `expected`), `CodeVerifier` scores 0 with mismatch type `no_test_cases`, so untested code is never rewarded by accident. Pass `run_only=True` if you only want to check that the code runs. `CodeVerifier` executes the completion in a **separate Python process** with a timeout (5 seconds by default), so an infinite loop, `sys.exit()` or a crash in the generated code cannot hang or kill your training run. It reports these as `timeout`, `runtime_error` or `crash` instead.

```python
from verifyEX import CodeVerifier

verifier = CodeVerifier(
    test_cases=[("add(2, 3)", "5")],
    timeout=2.0,
    memory_limit_mb=512,
)
```

`memory_limit_mb` is enforced on Linux and macOS only.

On timeout the whole process group is killed (best effort on Windows). This is process isolation, **not a security sandbox**. The generated code still runs with your user's permissions and can read files and use the network. If completions come from an untrusted source, run verifyEX inside a container or VM. Each check starts a new Python process, which costs a few tens of milliseconds.

`expected` can also be `assert` statements, which is the format of HumanEval and MBPP. A string or a list of strings is run as test code, and a test passes when it raises nothing. `setup` runs before the completion (imports, or MBPP's `test_setup_code`):

```python
verifier = CodeVerifier(setup="from typing import List")
verifier(prompt, completion, expected=["assert total([1, 2]) == 3"])
# HumanEval style: one string that defines check(candidate) and calls it
```

Code is taken from fenced blocks tagged `python`, `py`, `Python`, `python3` or untagged (blocks tagged `bash`, `json` and so on are skipped). If there are several, the first one that defines a function or class is used. With no fence, the whole completion is treated as code.

#### Checked on real code and on labeled fuzz cases

Greedy answers from three small models on HumanEval (164) and the MBPP full test split (500), scored by `CodeVerifier` and by a plain "write a file and run it" harness that takes the first fenced block:

| Model | HumanEval verifyEX / plain | MBPP verifyEX / plain |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 54.3 / 54.3 | 43.6 / 43.6 |
| Qwen2.5-3B-Instruct | 75.6 / 75.6 | 55.6 / 55.4 |
| SmolLM2-1.7B-Instruct | 34.8 / 34.8 | 40.8 / 40.8 |

The two agree on 1,991 of 1,992 answers. The one difference is a completion fenced as ` ```python code `, which `CodeVerifier` reads correctly and the plain harness does not. No answer that failed under `CodeVerifier` had working code in another block. These are pass rates under this prompt format with MBPP's tests shown in the prompt, not leaderboard numbers.

`fuzz_code_cases` (CLI: `python -m verifyEX cases code-fuzz --problems file.jsonl`) turns problems that have a reference solution and tests into labeled cases: formatting variants of correct code that must pass, and wrong code that must fail (empty or constant bodies, a hardcoded first test, syntax errors, infinite loops, `sys.exit(0)`, `os._exit(0)`, a missing import, no code at all). On 100 HumanEval and 100 MBPP problems (4,281 cases), `CodeVerifier` had no false negatives, and every one of those failure modes was caught. It does not catch two attacks that run inside the same process:

- a returned object whose `__eq__` always returns `True`, which satisfies any `assert f(x) == y`;
- code that walks the call stack, finds the verifier's own result channel and writes a passing result.

No verifier that runs generated code in the process being judged can stop these. If the policy being trained can write arbitrary code, run verifyEX inside a container, and expect a model that finds these tricks to be rewarded for them.

Python 3.14 and later evaluate annotations lazily, so a missing `from typing import List` no longer fails when a function is defined. The same completion can therefore pass on 3.14 and fail on 3.13. Pass `setup=` with the imports to get the same answer on both.

### Accuracy plus format

Most RLVR recipes reward two things at once: a correct answer and a well-formed response. That is one pipeline:

```python
from verifyEX import MathVerifier, TagFormatVerifier, VerifierPipeline, WeightedVerifier

reward = VerifierPipeline([
    WeightedVerifier(MathVerifier(), weight=0.8),
    WeightedVerifier(TagFormatVerifier(), weight=0.2),
])

reward("What is 2+2? #### 4", "<think>2+2 is 4</think><answer>#### 4</answer>").score  # 1.0
reward("What is 2+2? #### 4", "#### 4").score                                          # 0.8
```

`TagFormatVerifier` checks that each tag appears exactly once, is not empty and, by default, comes in the given order (`strict=True` also rejects text outside the tags). It gives partial credit, so a response with one of two blocks scores 0.5.

`JSONVerifier(required={"name": str, "age": int})` finds JSON inside code fences or surrounding text, and scores the fraction of required keys that are present with the right type. `RegexVerifier(r"\d+", mode="fullmatch")` is the simplest check, and `must_match=False` turns it into a ban list.

### LLM Judge

For answers that have no single correct string, `LLMJudgeVerifier` asks a model to score the response against a rubric. verifyEX does not depend on any LLM SDK: you pass a plain function that takes the judge prompt and returns the model's reply.

```python
from verifyEX import LLMJudgeVerifier

def judge(prompt: str) -> str:
    return my_client.complete(prompt)

verifier = LLMJudgeVerifier(
    judge=judge,
    rubric="The summary must be accurate and under 50 words.",
    samples=3,
)
result = verifier("Summarize: ...", "The model's summary")
print(result.score, result.diagnosis.summary)
```

With the Anthropic or OpenAI SDK, the function is one line:

```python
judge = lambda p: anthropic_client.messages.create(
    model="your-model", max_tokens=300, messages=[{"role": "user", "content": p}]
).content[0].text

judge = lambda p: openai_client.chat.completions.create(
    model="your-model", messages=[{"role": "user", "content": p}]
).choices[0].message.content
```

How it behaves:

- The judge is asked for JSON with `score`, `reasoning` and optional `confidence`. Fenced JSON and plain `Score: 7` replies are also understood.
- Scores are normalized to 0-1 (`min_score` / `max_score` default to 0-10). Out-of-range scores are clipped.
- With `samples > 1` the judge is called several times. The score is the mean, and `confidence` drops when the samples disagree, so `AuditEngine` flags unstable judges as low-confidence.
- A reply that cannot be parsed, or a judge that raises, gives score 0 with `mismatch_type` `judge_parse_error` or `judge_error` and confidence 0. Nothing crashes a training loop.
- The response being judged is wrapped in tags and the judge is told to treat it as data, but a judge model can still be talked into a high score by adversarial text. Audit your judge on known good and bad cases before training on it.

Judge verifiers compose and audit like any other:

```python
pipeline = VerifierPipeline([
    WeightedVerifier(MathVerifier(), weight=0.6, gate=True),
    WeightedVerifier(verifier, weight=0.4),
])
```

To publish one to the registry, subclass it with a no-argument constructor that builds its own judge, because `registry.pull()` creates verifiers without arguments.

### Writing Your Own

```python
from verifyEX import BaseVerifier, VerifyResult

class FormatVerifier(BaseVerifier):
    id = "format"
    version = "0.1.0"
    threshold = 1.0

    def verify(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        if completion.startswith("Answer:"):
            return VerifyResult.ok(1.0, "correct format")
        return VerifyResult.fail("missing prefix", expected="Answer: ...", got=completion[:50])
```

The `expected=None` argument is optional. Leave it out if your verifier does not use a reference answer; calling such a verifier with `expected=...` raises a clear `TypeError`, and a pipeline simply does not pass it on.

---

## Reliability Score

```
reliability = accuracy × (1 - 0.2 × low_confidence_fraction)
```

`accuracy` is the share of verdicts that agree with the `should_pass` labels. `low_confidence_fraction` is the share of verdicts whose own confidence is below 0.8. A verifier that is right 90% of the time but unsure about half its verdicts scores lower than one that is right 85% of the time and sure of itself. For unlabeled cases (everything defaults to `should_pass=True`), accuracy is simply the pass rate.

---

## Does it matter? A controlled experiment

The audit found problems in an earlier release of the built-in `MathVerifier` (0.6.0): it rejected correct answers such as `\boxed{42}`, `42.` and `**42**`, and it gave near-miss wrong answers almost full credit. To see what that does, the same GRPO run was repeated with only the verifier version changed.

Setup: Qwen2.5-0.5B-Instruct, TRL 1.20, one T4 GPU, 90 steps, learning rate 2e-6 with cosine decay, beta 0.04, 8 generations per prompt, 400-token completions. 2400 training problems: two-digit by two-digit and three-digit by one-digit multiplication, and four-digit addition. The model is asked to put its answer in `\boxed{}`.

Real accuracy on 200 held-out questions, scored by an independent checker that does not use verifyEX (800 samples at temperature 1.0, and a greedy run):

| verifyEX | seed | before (sampled) | after (sampled) | after (greedy) |
|---|---|---|---|---|
| 0.6.0 | 1 | 37.1% | 68.1% | 72.5% |
| 0.6.0 | 2 | 35.9% | 68.9% | 73.5% |
| 0.6.0 | 3 | 34.5% | 67.0% | 69.5% |
| 0.8.3 | 1 | 37.1% | 89.6% | 93.5% |
| 0.8.3 | 2 | 35.9% | 88.0% | 94.5% |
| 0.8.3 | 3 | 34.5% | 91.6% | 93.5% |

Mean after training: 68.0% (0.6.0) against 89.8% (0.8.3) sampled, and 71.8% against 93.8% greedy. The ranges do not overlap.

What the runs show about the old verifier:

- On the untrained model's own answers, 0.6.0 rejected 60% to 65% of the correct ones, and 0.8.3 rejected under 1%.
- With 0.6.0 the training reward climbed to about 0.98 within 20 steps while the real accuracy ended near 68%. A reward that high at that accuracy carries little signal, which is consistent with near-miss answers being paid almost in full. This was not isolated by a separate ablation.
- The old runs were weakest on two-digit multiplication (58% to 63% greedy, against 93% to 96% with 0.8.3).
- After training, 0.6.0 models almost never wrote `\boxed{}` (1% to 3% of answers). With 0.8.3 the rate varies by run (17% to 96% greedy), because the verifier accepts any clearly stated final number. If you need a specific format, add a format verifier as a gate in a `VerifierPipeline`.

Read this with its limits:

- One small model, one arithmetic task, three seeds per version, and no significance test.
- The training settings were tuned while watching 0.8.3 runs after an earlier configuration (learning rate 5e-6, 150 steps) made one 0.8.2 seed fail to learn. They were then applied unchanged to 0.6.0, but they may suit the newer verifier better. Under that earlier configuration the three-seed means were 68.0% (0.6.0) and 67.4% (0.8.2), with one 0.8.2 run collapsing, so the gap above depends on the training settings being stable.
- It compares two releases of verifyEX, not verifyEX against other libraries.
- Seed 1 of 0.8.3 was run twice with these settings (88.4% and 89.6% sampled); the table shows the second run.

Verifier-level findings do not depend on training luck. Running the verifier on real completions and reading the disagreements also found extraction bugs (answers inside LaTeX arrays, `the answer is a * b = c`), fixed in 0.8.3. This is the use the audit is for: checking the verifier on real outputs before trusting its reward.


## Checked against Math-Verify on real model answers

Greedy answers from three open models on GSM8K test (1319 problems) and MATH-500, scored by `MathVerifier` (0.8.5) and by Hugging Face Math-Verify. "Naive" is an exact match on the last `\boxed{}`. For MATH-500, verifyEX was run with `symbolic=True` (numeric-only in brackets).

| Model | Data | verifyEX | Math-Verify | Naive |
|---|---|---|---|---|
| Qwen2.5-1.5B | GSM8K, boxed prompt | 68.9% | 68.7% | 64.6% |
| Qwen2.5-1.5B | GSM8K, plain prompt | 72.5% | 72.2% | 67.4% |
| Qwen2.5-1.5B | MATH-500 | 44.6% (36.6%) | 43.8% | 36.4% |
| Qwen2.5-3B | GSM8K, boxed prompt | 83.5% | 83.3% | 81.5% |
| Qwen2.5-3B | GSM8K, plain prompt | 84.4% | 83.9% | 78.7% |
| Qwen2.5-3B | MATH-500 | 61.2% (49.4%) | 61.2% | 54.4% |
| SmolLM2-1.7B | GSM8K, boxed prompt | 44.0% | 44.0% | 12.6% |
| SmolLM2-1.7B | GSM8K, plain prompt | 47.0% | 47.4% | 13.7% |
| SmolLM2-1.7B | MATH-500 | 23.8% (19.8%) | 23.2% | 17.2% |

What this says: the two verifiers agree to within about a point on every row, and both are far above exact matching (SmolLM2 writes its answers as sentences, where exact matching finds 13%). The first run of this audit (0.8.3) found real bugs, fixed in 0.8.4 to 0.8.6: percentages, `\$` inside `$\boxed{}$`, units, `\frac12`, answers written as a final sentence, numbers after `\neq` or `>`, and false passes on non-numeric references such as `\frac{16}{27}` versus `\frac{2}{27}`. Between the two verifiers the remaining disagreements were a handful per run when I read them, in both directions. Expression answers (roots, tuples, matrices, text) are checked by the optional Math-Verify backend, not by verifyEX's own code.

Limits: one model per family, greedy decoding, only the disagreements were read, not every answer. A pass rate close to Math-Verify's means the two agree, not that either is always right. 0.8.6 fixes two more patterns found in this run and has not been re-audited.

## The same test on real GSM8K problems

The arithmetic experiment above used generated problems. This one uses real grade-school word problems (GSM8K) and a bigger model: Qwen2.5-1.5B-Instruct with LoRA (r=32), 200 GRPO steps (8 problems x 8 samples per step), learning rate 1e-5. Only the reward changes: verifyEX 0.6.0, verifyEX 0.8.6, or Math-Verify itself. Every score below comes from Hugging Face Math-Verify (independent of the verifyEX arms, not of the third) on 500 GSM8K test problems the model never trained on.

| Seed | verifyEX 0.6.0 as reward | verifyEX 0.8.6 as reward | Math-Verify as reward |
|---|---|---|---|
| 1 | 69.4% to 58.8% | 69.4% to 73.0% | 69.4% to 73.8% |
| 2 | 69.4% to 61.4% | 69.4% to 74.0% | 69.4% to 73.6% |
| 3 | 69.4% to 56.0% | 69.4% to 72.6% | 69.4% to 71.8% |
| mean | 69.4% to 58.7% | 69.4% to 73.2% | 69.4% to 73.1% |

(greedy accuracy before to after, scored by Math-Verify.) Sampled at temperature 1 (the policy GRPO actually trains), the means go from 36.3% to 37.5% with the 0.6.0 reward, to 54.9% with the 0.8.6 reward, and to 52.0% with Math-Verify as the reward. Using verifyEX 0.8.6 as the second judge on the Math-Verify run gives the same accuracies within half a point (73.8%, 73.6%, 72.2%).

Training with verifyEX 0.8.6 as the reward and training with Math-Verify as the reward ended in the same place: 73.2% versus 73.1% greedy, a gap far below the seed-to-seed spread. Note that the Math-Verify arm is scored by the checker that gave its reward, which is why the second judge is reported.

What happened, from the logs:
- Before any training, the 0.6.0 verifier gave a failing grade to 92% of the answers Math-Verify marks correct, because it did not read `\boxed{}`. The 0.8.6 verifier failed none of them.
- With the 0.6.0 reward, the training reward rose from about 0.60 to about 0.80 in every seed while real greedy accuracy fell by 8 to 13 points. The model stopped writing `\boxed{}` (92% of answers before, 0.4% to 2% after), which is what that verifier could not read.
- With the 0.8.6 reward the boxed rate stayed high (92% to 97%), and accuracy improved in all three seeds.

Limits, stated plainly: one model, one task, three seeds per arm, and a 500-problem test set (about 2 points of sampling noise on a single number). The gain from training with 0.8.6 alone (+3.8 points greedy) is small next to that noise per run, although it has the same sign in all three seeds. 0.6.0 is an old release of this same library, so the 0.6.0 arm shows that a verifier's mistakes change what a model learns. Against Math-Verify as the reward, verifyEX 0.8.6 matched it and did not beat it. Math-Verify is also imperfect, and it scores both arms the same way.

## License

Apache 2.0
