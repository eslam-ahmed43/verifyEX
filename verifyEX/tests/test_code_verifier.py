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
    v = CodeVerifier(run_only=True)
    r = v("", "x = 1 + 1")
    assert r.passed


def test_code_in_markdown():
    v = CodeVerifier(test_cases=[("f(3)", "9")])
    r = v("", "```python\ndef f(x):\n    return x * x\n```")
    assert r.passed


import sys

import pytest as _pytest


def test_infinite_loop_times_out():
    v = CodeVerifier(timeout=0.5)
    r = v("", "while True:\n    pass")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "timeout"


def test_infinite_loop_in_test_call_times_out():
    v = CodeVerifier(test_cases=[("spin()", "1")], timeout=0.5)
    r = v("", "def spin():\n    while True:\n        pass")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "timeout"


def test_sys_exit_does_not_kill_the_caller():
    v = CodeVerifier()
    r = v("", "import sys\nsys.exit(3)")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "runtime_error"
    assert "SystemExit" in r.diagnosis.summary


def test_hard_exit_is_reported_as_crash():
    v = CodeVerifier()
    r = v("", "import os\nos._exit(7)")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "crash"


def test_printing_does_not_break_the_result():
    v = CodeVerifier(test_cases=[("f()", "1")])
    r = v("", "print('noise' * 1000)\ndef f():\n    print('more noise')\n    return 1")
    assert r.passed


def test_test_case_error_is_reported():
    v = CodeVerifier(test_cases=[("boom()", "1")])
    r = v("", "def boom():\n    raise KeyError('k')")
    assert not r.passed
    assert any("[ERROR]" in e and "KeyError" in e for e in r.diagnosis.evidence)


def test_main_guard_does_not_run():
    v = CodeVerifier(run_only=True)
    r = v("", "if __name__ == '__main__':\n    raise RuntimeError('should not run')")
    assert r.passed


def test_caller_state_is_not_touched():
    marker = {"value": 1}
    v = CodeVerifier()
    v("", "import builtins\nbuiltins.print = None")
    assert callable(print)
    assert marker["value"] == 1


def test_invalid_timeout():
    with _pytest.raises(ValueError):
        CodeVerifier(timeout=0)


@_pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS is only enforced on Linux")
def test_memory_limit():
    v = CodeVerifier(memory_limit_mb=300, timeout=10, run_only=True)
    r = v("", "x = bytearray(2 * 1024 * 1024 * 1024)")
    assert not r.passed
    assert r.diagnosis.mismatch_type in ("runtime_error", "crash")
