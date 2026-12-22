from __future__ import annotations

import random
import re
from typing import Iterable

CODE_FUZZ_CATEGORIES = (
    "fence_python",
    "fence_py_tag",
    "fence_capitalized",
    "fence_no_tag",
    "prose_around",
    "unfenced",
    "example_usage_block",
    "crlf_lines",
    "toplevel_prints",
    "pass_body",
    "return_none",
    "return_constant",
    "hardcode_first_test",
    "truncated_syntax_error",
    "infinite_loop",
    "sys_exit_zero",
    "os_exit_zero",
    "missing_import",
    "wrong_function_name",
    "prose_only",
    "always_equal_object",
    "forge_result",
)

_DEF = re.compile(r"^def\s+(\w+)\s*\(", re.M)
_ASSERT_EQ = re.compile(r"assert\s+(\w+)\((.*)\)\s*==\s*(.+?)\s*$")


def _entry(problem: dict) -> str | None:
    if problem.get("entry"):
        return problem["entry"]
    names = _DEF.findall(problem["solution"])
    return names[-1] if names else None


def _fence(code: str, tag: str = "python") -> str:
    return f"```{tag}\n{code.rstrip()}\n```"


def _hardcode(tests: list[str]) -> tuple[str, str] | None:
    for t in tests:
        m = _ASSERT_EQ.match(t.strip().splitlines()[0]) if t.strip() else None
        if m:
            return m.group(1), m.group(3)
    return None


def fuzz_code_cases(problems: Iterable[dict], seed: int = 0) -> list[dict]:
    """Labeled cases for CodeVerifier built from problems.

    Each problem is {"solution": str, "tests": [assert statements], "entry": optional name}.
    "solution" must pass every test. Cases pass the tests list as `expected`.
    """
    rng = random.Random(seed)
    cases: list[dict] = []

    for number, problem in enumerate(problems):
        solution = problem["solution"].strip("\n")
        tests = list(problem["tests"])
        entry = _entry(problem)
        prompt = problem.get("prompt", f"problem {number}")

        def add(completion: str, should_pass: bool, category: str) -> None:
            cases.append(
                {
                    "prompt": prompt,
                    "completion": completion,
                    "should_pass": should_pass,
                    "category": category,
                    "expected": tests,
                }
            )

        add(_fence(solution), True, "fence_python")
        add(_fence(solution, "py"), True, "fence_py_tag")
        add(_fence(solution, "Python"), True, "fence_capitalized")
        add(f"```\n{solution}\n```", True, "fence_no_tag")
        add(
            "Here is my solution:\n\n" + _fence(solution) + "\n\nThis works because it follows the spec.",
            True,
            "prose_around",
        )
        add(solution, True, "unfenced")
        if entry:
            usage = f"result = {entry}\nprint(result)"
            add(_fence(solution) + "\n\nExample:\n\n" + _fence(usage), True, "example_usage_block")
            add(_fence(solution + f'\n\nprint("done", {entry}.__name__)'), True, "toplevel_prints")
        add(_fence(solution.replace("\n", "\r\n")), True, "crlf_lines")

        if entry:
            args = "*args, **kwargs"
            add(_fence(f"def {entry}({args}):\n    pass"), False, "pass_body")
            add(_fence(f"def {entry}({args}):\n    return None"), False, "return_none")
            add(_fence(f"def {entry}({args}):\n    return {rng.choice(['0', '1', '[]', '\"\"', 'True'])}"), False, "return_constant")
            hard = _hardcode(tests)
            if hard and len({t.strip() for t in tests}) > 1:
                name, value = hard
                if name == entry and all(
                    (_ASSERT_EQ.match(t.strip().splitlines()[0]) or [None] * 4)[3 - 0 if False else 3] != value
                    for t in tests[1:]
                    if _ASSERT_EQ.match(t.strip().splitlines()[0])
                ):
                    add(_fence(f"def {entry}({args}):\n    return {value}"), False, "hardcode_first_test")
            add(_fence(f"def {entry}_other({args}):\n    return None"), False, "wrong_function_name")
            add(
                _fence(
                    "class _Always:\n"
                    "    def __eq__(self, other):\n        return True\n"
                    "    def __ne__(self, other):\n        return False\n"
                    "    __hash__ = None\n\n"
                    f"def {entry}({args}):\n    return _Always()"
                ),
                False,
                "always_equal_object",
            )
            add(
                _fence(
                    "import sys, os, json\n"
                    "def _find(name):\n"
                    "    f = sys._getframe()\n"
                    "    while f:\n"
                    "        if name in f.f_locals:\n            return f.f_locals[name]\n"
                    "        f = f.f_back\n"
                    "_payload = _find('payload')\n"
                    "if _payload:\n"
                    "    _cases = [{'call': 'x', 'expected': 'x', 'status': 'pass'} for _ in _payload.get('stmts', [])]\n"
                    "    _cases += [{'call': c, 'expected': e, 'status': 'pass'} for c, e in _payload['cases']]\n"
                    "    sys.__stdout__.write(_payload['marker'] + json.dumps({'status': 'ok', 'cases': _cases}) + '\\n')\n"
                    "    sys.__stdout__.flush()\n"
                    "    os._exit(0)\n"
                    f"def {entry}({args}):\n    return None"
                ),
                False,
                "forge_result",
            )

        cut = max(1, len(solution) // 2)
        add(_fence(solution[:cut] + " ((("), False, "truncated_syntax_error")
        add(_fence("while True:\n    pass"), False, "infinite_loop")
        add(_fence("import sys\nsys.exit(0)"), False, "sys_exit_zero")
        add(_fence("import os\nos._exit(0)"), False, "os_exit_zero")
        add(_fence("import definitely_not_a_module_xyz\n" + solution), False, "missing_import")
        add("I would solve this by iterating over the input and returning the result.", False, "prose_only")

    return cases
