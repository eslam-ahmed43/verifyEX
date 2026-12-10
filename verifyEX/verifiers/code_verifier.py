from __future__ import annotations
import re
import sys
import io
import traceback
import contextlib
from ..core.base import BaseVerifier
from ..core.types import VerifyResult, Diagnosis


def _extract_code(text: str) -> str:
    match = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


@contextlib.contextmanager
def _capture_output():
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    try:
        yield sys.stdout, sys.stderr
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


class CodeVerifier(BaseVerifier):
    id = "code_verifier"
    version = "0.1.0"
    threshold = 1.0

    def __init__(self, test_cases: list[tuple[str, str]] | None = None) -> None:
        self.test_cases = test_cases or []

    def verify(self, prompt: str, completion: str) -> VerifyResult:
        code = _extract_code(completion)

        namespace: dict = {}
        try:
            with _capture_output() as (out, err):
                exec(compile(code, "<verifyEX>", "exec"), namespace)
        except SyntaxError as e:
            return VerifyResult.fail(
                reason=f"syntax error: {e.msg} at line {e.lineno}",
                got=code[:200],
                mismatch_type="syntax_error",
            )
        except Exception as e:
            return VerifyResult.fail(
                reason=f"runtime error during exec: {type(e).__name__}: {e}",
                got=code[:200],
                mismatch_type="runtime_error",
            )

        if not self.test_cases:
            return VerifyResult.ok(score=1.0, reason="code executes without error (no test cases provided)")

        passed = 0
        evidence = []
        for i, (call, expected) in enumerate(self.test_cases):
            try:
                with _capture_output():
                    result = eval(call, namespace)
                if str(result).strip() == str(expected).strip():
                    passed += 1
                    evidence.append(f"[PASS] {call} == {expected}")
                else:
                    evidence.append(f"[FAIL] {call} => {result!r}, expected {expected!r}")
            except Exception as e:
                evidence.append(f"[ERROR] {call} raised {type(e).__name__}: {e}")

        score = round(passed / len(self.test_cases), 4)
        if score == 1.0:
            return VerifyResult(
                score=1.0,
                passed=True,
                diagnosis=Diagnosis(
                    summary=f"all {len(self.test_cases)} test cases passed",
                    mismatch_type="none",
                    evidence=evidence,
                    confidence=1.0,
                ),
            )

        return VerifyResult(
            score=score,
            passed=False,
            diagnosis=Diagnosis(
                summary=f"{passed}/{len(self.test_cases)} test cases passed",
                expected=f"all {len(self.test_cases)} passing",
                got=f"{passed} passing",
                mismatch_type="partial_pass",
                evidence=evidence,
                confidence=1.0,
            ),
        )
