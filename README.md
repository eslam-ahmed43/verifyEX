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

### Troubleshooting

**`verifyex` is not recognized (Windows).** pip installs the command into a `Scripts` folder that may not be on your PATH. Either run it through Python, which always works:

```bash
python -m verifyEX --version
```

or add the folder pip printed in its warning to your PATH, then open a new terminal.

**Import name.** The package is installed as `verifyEX` and imported as `verifyEX`:

```python
from verifyEX import MathVerifier
```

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
verifyex audit math --cases cases.jsonl
verifyex audit my_verifier.py:MyVerifier --cases cases.jsonl --min-reliability 0.9
verifyex verify math --prompt "What is 2+2? #### 4" --completion "#### 4"
verifyex list
```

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
| `CodeVerifier` | Python code execution | 1.0 |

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
