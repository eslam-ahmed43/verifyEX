import pytest
from verifyEX.verifiers import CodeVerifier


def test_all_pass():
    v = CodeVerifier(test_cases=[("add(2, 3)", "5"), ("add(0, 0)", "0")])
    r = v("", "def add(a, b):\n    return a + b")
    assert r.passed and r.score == 1.0


def test_partial_pass():
    v = CodeVerifier(test_cases=[("add(2, 3)", "5"), ("add(2, 3)", "99")])
    r = v("", "def add(a, b):\n    return a + b")
    assert not r.passed
    assert r.score == 0.5
    assert r.diagnosis.mismatch_type == "partial_pass"


def test_syntax_error():
    v = CodeVerifier()
    r = v("", "def broken(:\n    pass")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "syntax_error"


def test_runtime_error():
    v = CodeVerifier()
    r = v("", "raise ValueError('oops')")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "runtime_error"


def test_no_test_cases_exec_ok():
    v = CodeVerifier()
    r = v("", "x = 1 + 1")
    assert r.passed


def test_code_in_markdown():
    v = CodeVerifier(test_cases=[("f(3)", "9")])
    r = v("", "```python\ndef f(x):\n    return x * x\n```")
    assert r.passed
