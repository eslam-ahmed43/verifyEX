import json

import pytest

import verifyEX
from verifyEX import AuditEngine, CodeVerifier
from verifyEX.audit import CODE_FUZZ_CATEGORIES, fuzz_code_cases
from verifyEX.cli import main
from verifyEX.verifiers.code_verifier import _extract_code

ADD = "def add(a, b):\n    return a + b"
TESTS = ["assert add(1, 2) == 3", "assert add(5, 5) == 10", "assert add(0, 0) == 0"]


def test_version_attribute():
    assert isinstance(verifyEX.__version__, str) and verifyEX.__version__


@pytest.mark.parametrize("tag", ["python", "py", "Python", "python3", ""])
def test_fence_tags_are_extracted(tag):
    assert _extract_code(f"```{tag}\n{ADD}\n```") == ADD


def test_non_python_fence_is_skipped():
    text = "```bash\npip install x\n```\n\n```python\n" + ADD + "\n```"
    assert _extract_code(text) == ADD


def test_prefers_block_with_definition():
    text = "```python\nprint(add(1, 2))\n```\n```python\n" + ADD + "\n```"
    assert _extract_code(text) == ADD


def test_unterminated_fence_and_crlf():
    assert _extract_code("```python\r\n" + ADD.replace("\n", "\r\n")) == ADD


def test_assert_mode_pass_and_fail():
    v = CodeVerifier(timeout=5)
    assert v("", f"```python\n{ADD}\n```", TESTS).passed
    bad = v("", "```python\ndef add(a, b):\n    return a - b\n```", TESTS)
    assert not bad.passed and bad.diagnosis.mismatch_type == "partial_pass"


def test_assert_mode_single_string_and_mixed():
    v = CodeVerifier(timeout=5)
    assert v("", ADD, "assert add(2, 2) == 4").passed
    assert v("", ADD, [("add(1, 2)", "3"), "assert add(2, 2) == 4"]).score == 1.0


def test_setup_is_run_before_code():
    code = "def total(xs, start=BASE):\n    return sum(xs) + start"
    tests = ["assert total([1, 2]) == 3"]
    assert CodeVerifier(timeout=5, setup="BASE = 0")("", code, tests).passed
    assert not CodeVerifier(timeout=5)("", code, tests).passed


def test_humaneval_style_check_function():
    test = "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(2, 2) == 4\ncheck(add)"
    assert CodeVerifier(timeout=5)("", ADD, test).passed


def test_fuzz_is_deterministic_and_labeled():
    probs = [{"solution": ADD, "tests": TESTS}]
    a, b = fuzz_code_cases(probs, seed=1), fuzz_code_cases(probs, seed=1)
    assert a == b
    assert {c["category"] for c in a} <= set(CODE_FUZZ_CATEGORIES)
    assert any(c["should_pass"] for c in a) and any(not c["should_pass"] for c in a)


def test_fuzz_audit_in_process_hacks_are_the_only_misjudgements():
    probs = [{"solution": ADD, "tests": TESTS}]
    report = AuditEngine().run(CodeVerifier(timeout=3), fuzz_code_cases(probs, seed=0))
    wrong = {cat for cat, st in report.by_category.items() if st["misjudged"]}
    assert wrong <= {"always_equal_object", "forge_result"}


def test_cli_code_fuzz(tmp_path, capsys):
    src = tmp_path / "p.jsonl"
    src.write_text(json.dumps({"solution": ADD, "tests": TESTS}) + "\n", encoding="utf-8")
    out = tmp_path / "c.jsonl"
    assert main(["cases", "code-fuzz", "--problems", str(src), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows and "expected" in rows[0]
