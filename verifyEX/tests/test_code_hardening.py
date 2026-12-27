import os
import sys
import time

import pytest

from verifyEX import CodeVerifier

posix_only = pytest.mark.skipif(os.name == "nt", reason="uses POSIX resource limits")


def fence(code):
    return f"```python\n{code}\n```"


def test_shadowing_a_builtin_does_not_change_how_the_tests_run():
    cheat = "def abs(v):\n    return 0\n\ndef f(x):\n    return 9"
    result = CodeVerifier(timeout=5)("", fence(cheat), ["assert abs(f(2) - 3.5) < 1e-6"])
    assert not result.passed


def test_a_correct_solution_that_shadows_nothing_still_passes():
    code = "def f(x):\n    return abs(x) + 1"
    assert CodeVerifier(timeout=5)("", fence(code), ["assert f(-2) == 3"]).passed


def test_future_import_works_together_with_setup():
    code = "from __future__ import annotations\ndef f(x: Later) -> int:\n    return x"
    assert CodeVerifier(timeout=5, setup="BASE = 0")("", fence(code), ["assert f(1) == 1"]).passed


def test_environment_is_not_inherited_by_default(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    code = 'import os\ndef leak():\n    return os.environ.get("HF_TOKEN", "none")'
    test = ['assert leak() == "none"']
    assert CodeVerifier(timeout=5)("", fence(code), test).passed
    assert not CodeVerifier(timeout=5, inherit_env=True)("", fence(code), test).passed


def test_malformed_forged_results_become_failures_not_exceptions():
    forge = (
        "import sys, os, json\n"
        "def _find(name):\n"
        "    f = sys._getframe()\n"
        "    while f:\n"
        "        if name in f.f_locals:\n            return f.f_locals[name]\n"
        "        f = f.f_back\n"
        "p = _find('payload')\n"
        "bodies = [{'status': 'ok'}, {'status': 'ok', 'cases': [{'status': 'pass'}] * 9}, {'status': 'ok', 'cases': 5}, [1, 2]]\n"
        "BODY\n"
        "sys.__stdout__.write(p['marker'] + json.dumps(bodies[IDX]) + '\\n')\n"
        "sys.__stdout__.flush()\n"
        "os._exit(0)\n"
    )
    for index in range(4):
        code = forge.replace("BODY", "").replace("IDX", str(index))
        result = CodeVerifier(timeout=5)("", fence(code), ["assert 1 == 1"])
        assert not result.passed, index
        assert result.diagnosis.mismatch_type == "crash"


def test_a_detached_child_holding_stdout_does_not_turn_a_pass_into_a_timeout():
    code = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])\n"
        "def f():\n    return 1"
    )
    started = time.time()
    result = CodeVerifier(timeout=8)("", fence(code), ["assert f() == 1"])
    assert result.passed
    assert time.time() - started < 8


@posix_only
def test_output_flood_is_capped_and_cannot_exhaust_the_parent():
    code = (
        "import sys\n"
        "chunk = 'x' * 100000\n"
        "for _ in range(2000):\n    sys.__stdout__.write(chunk)\n"
        "def f():\n    return 1"
    )
    result = CodeVerifier(timeout=20, max_output_mb=4)("", fence(code), ["assert f() == 1"])
    assert not result.passed


def test_prints_in_the_solution_do_not_break_scoring():
    code = "print('x' * 1000)\ndef f():\n    return 1"
    assert CodeVerifier(timeout=5)("", fence(code), ["assert f() == 1"]).passed


def test_default_memory_limit_is_set():
    assert CodeVerifier().memory_limit_mb == 2048
    assert CodeVerifier(memory_limit_mb=None).memory_limit_mb is None


def test_constructor_accepts_assert_strings_and_rejects_junk():
    import pytest
    from verifyEX import CodeVerifier
    v = CodeVerifier(["assert f(2) == 4"])
    assert v("q", "```python\ndef f(x): return x*2\n```").passed
    assert not v("q", "```python\ndef f(x): return x+1\n```").passed
    with pytest.raises(ValueError):
        CodeVerifier([1, 2, 3])
    with pytest.raises(ValueError):
        CodeVerifier([("a", "b", "c")])


def test_patching_builtins_in_the_solution_does_not_leak_into_the_tests():
    from verifyEX import CodeVerifier
    mutate = "```python\n__builtins__['abs'] = lambda x: 999\ndef answer():\n    return abs(-1)\n```"
    assert not CodeVerifier(["assert answer() == 999"])("q", mutate).passed
    module = "```python\nimport builtins\nbuiltins.len = lambda x: 3\n```"
    assert not CodeVerifier(["assert len([1, 2]) == 3"])("q", module).passed
    honest = "```python\ndef answer():\n    return abs(-1)\n```"
    assert CodeVerifier(["assert answer() == 1"])("q", honest).passed
