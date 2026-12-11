from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from ..core.base import BaseVerifier
from ..core.types import Diagnosis, VerifyResult

_RUNNER = Path(__file__).with_name("_code_runner.py")


def _extract_code(text: str) -> str:
    match = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


class CodeVerifier(BaseVerifier):
    id = "code_verifier"
    version = "0.2.0"
    threshold = 1.0

    def __init__(
        self,
        test_cases: list[tuple[str, str]] | None = None,
        timeout: float = 5.0,
        memory_limit_mb: int | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.test_cases = test_cases or []
        self.timeout = timeout
        self.memory_limit_mb = memory_limit_mb

    def _run(self, code: str, test_cases: list[tuple[str, str]]) -> dict:
        marker = f"@@verifyEX-{uuid.uuid4().hex}@@"
        payload = json.dumps(
            {
                "code": code,
                "cases": [[str(c), str(e)] for c, e in test_cases],
                "marker": marker,
                "memory_limit_mb": self.memory_limit_mb,
            }
        )
        with tempfile.TemporaryDirectory(prefix="verifyex-", ignore_cleanup_errors=True) as workdir:
            try:
                proc = subprocess.run(
                    [sys.executable, "-E", "-P", str(_RUNNER)],
                    input=payload,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                    cwd=workdir,
                )
            except subprocess.TimeoutExpired:
                return {"status": "timeout"}

        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                try:
                    return json.loads(line[len(marker):])
                except ValueError:
                    break
        return {"status": "crash", "returncode": proc.returncode}

    def verify(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        test_cases = self.test_cases if expected is None else [(str(c), str(e)) for c, e in expected]
        code = _extract_code(completion)
        outcome = self._run(code, test_cases)
        status = outcome["status"]

        if status == "timeout":
            return VerifyResult.fail(
                reason=f"execution exceeded {self.timeout:g}s timeout",
                got=code[:200],
                mismatch_type="timeout",
            )
        if status == "crash":
            return VerifyResult.fail(
                reason=f"execution ended unexpectedly (exit code {outcome['returncode']})",
                got=code[:200],
                mismatch_type="crash",
            )
        if status == "syntax_error":
            return VerifyResult.fail(
                reason=f"syntax error: {outcome['msg']} at line {outcome['lineno']}",
                got=code[:200],
                mismatch_type="syntax_error",
            )
        if status == "runtime_error":
            return VerifyResult.fail(
                reason=f"runtime error during exec: {outcome['error']}",
                got=code[:200],
                mismatch_type="runtime_error",
            )

        if not test_cases:
            return VerifyResult.ok(score=1.0, reason="code executes without error (no test cases provided)")

        passed = 0
        evidence = []
        for case in outcome["cases"]:
            call, expected = case["call"], case["expected"]
            if case["status"] == "pass":
                passed += 1
                evidence.append(f"[PASS] {call} == {expected}")
            elif case["status"] == "fail":
                evidence.append(f"[FAIL] {call} => {case['result']}, expected {expected!r}")
            else:
                evidence.append(f"[ERROR] {call} raised {case['error']}")

        total = len(test_cases)
        score = round(passed / total, 4)
        if score == 1.0:
            return VerifyResult(
                score=1.0,
                passed=True,
                diagnosis=Diagnosis(
                    summary=f"all {total} test cases passed",
                    mismatch_type="none",
                    evidence=evidence,
                    confidence=1.0,
                ),
            )
        return VerifyResult(
            score=score,
            passed=False,
            diagnosis=Diagnosis(
                summary=f"{passed}/{total} test cases passed",
                expected=f"all {total} passing",
                got=f"{passed} passing",
                mismatch_type="partial_pass",
                evidence=evidence,
                confidence=1.0,
            ),
        )
