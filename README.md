# verifyEX

**Composable, auditable, and portable verifiers for LLM post-training.**

verifyEX is a zero-dependency Python library that fills the gap between reward signal generation and reward signal trust. It gives you three things no existing tool provides together:

1. **Audit** — measure how reliable a verifier actually is
2. **Compose** — combine verifiers with weighted scoring and gate logic
3. **Registry** — publish and pull verifiers like packages

---

## Why verifyEX

RLVR (Reinforcement Learning with Verifiable Rewards) is the dominant post-training paradigm in 2026. Every major reasoning model — DeepSeek-R1, QwQ, o1 — was trained with verifiers. But the verifiers themselves are untested black boxes.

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

### Compose

```python
from verifyEX import MathVerifier, CodeVerifier, VerifierPipeline, WeightedVerifier

pipeline = VerifierPipeline([
    WeightedVerifier(MathVerifier(), weight=0.7),
    WeightedVerifier(CodeVerifier(), weight=0.3, gate=True),
])
result = pipeline("prompt", "completion")
print(result.score)
```

### Audit

```python
from verifyEX import MathVerifier, AuditEngine

audit = AuditEngine()
cases = [
    ("What is 2+2? #### 4", "#### 4"),
    ("What is 10*5? #### 50", "#### 50"),
    ("What is 100/4? #### 25", "The answer is 30"),
]
report = audit.run(MathVerifier(), cases)
print(report.summary())
```

```
Verifier     : math_verifier
Total cases  : 3
Passed       : 2 (66.7%)
Failed       : 1
Avg score    : 0.9333
Reliability  : 0.6667
Mismatch types:
  none: 2
  wrong_value: 1
```

### Registry

```python
from verifyEX import MathVerifier, VerifierRegistry

registry = VerifierRegistry()
registry.publish(MathVerifier(), name="gsm8k-math", author="eslam", tags=["math", "gsm8k"])

v = registry.pull("gsm8k-math")
print(registry.list_verifiers())
```

---

## Command line

```bash
python -m verifyEX audit math --cases cases.jsonl
python -m verifyEX audit my_verifier.py:MyVerifier --cases cases.jsonl --min-reliability 0.9
python -m verifyEX verify math --prompt "What is 2+2? #### 4" --completion "#### 4"
python -m verifyEX list
```

`python -m verifyEX` works everywhere. If you install into a virtual environment (or with `pipx`), the shorter `verifyex` command is available too and takes the same arguments.

`cases.jsonl` holds one JSON object per line with `prompt` and `completion` fields (a JSON array works too). The target can be a built-in name (`math`, `code`), a Python file containing a `BaseVerifier` subclass, or a name from your local registry.

`--min-reliability` makes the command exit with code 1 when the score is too low, so you can gate a CI pipeline on verifier quality. `--json` prints the report as JSON.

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

### Running model-generated code

`CodeVerifier` executes the completion in a **separate Python process** with a timeout (5 seconds by default), so an infinite loop, `sys.exit()` or a crash in the generated code cannot hang or kill your training run. It reports these as `timeout`, `runtime_error` or `crash` instead.

```python
from verifyEX import CodeVerifier

verifier = CodeVerifier(
    test_cases=[("add(2, 3)", "5")],
    timeout=2.0,
    memory_limit_mb=512,
)
```

`memory_limit_mb` is enforced on Linux and macOS only.

This is process isolation, **not a security sandbox**. The generated code still runs with your user's permissions and can read files and use the network. If completions come from an untrusted source, run verifyEX inside a container or VM. Each check starts a new Python process, which costs a few tens of milliseconds.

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

    def verify(self, prompt: str, completion: str) -> VerifyResult:
        if completion.startswith("Answer:"):
            return VerifyResult.ok(1.0, "correct format")
        return VerifyResult.fail("missing prefix", expected="Answer: ...", got=completion[:50])
```

---

## Reliability Score

```
reliability = pass_rate × (1 - 0.2 × low_confidence_penalty)
```

A verifier with 80% pass rate but 50% low-confidence results scores lower than one with 70% pass rate and no uncertainty.

---

## License

Apache 2.0
