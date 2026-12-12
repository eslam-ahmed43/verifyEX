from __future__ import annotations

import json
import os
import re
import signal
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


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True, timeout=10,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass


class CodeVerifier(BaseVerifier):
    id = "code_verifier"
    version = "0.2.0"
    threshold = 1.0

    def __init__(
        self,
        test_cases: list[tuple[str, str]] | None = None,
        timeout: float = 5.0,
        memory_limit_mb: int | None = None,
        run_only: bool = False,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.test_cases = test_cases or []
        self.timeout = timeout
        self.memory_limit_mb = memory_limit_mb
        self.run_only = run_only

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
            kwargs: dict = {}
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True
            proc = subprocess.Popen(
                [sys.executable, "-E", "-P", str(_RUNNER)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=workdir,
                **kwargs,
            )
            try:
                stdout, _ = proc.communicate(payload, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                _kill_tree(proc)
                try:
                    proc.communicate(timeout=5)
                except Exception:
                    pass
                return {"status": "timeout"}
            _kill_tree(proc)

        for line in reversed(stdout.splitlines()):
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
            if self.run_only:
                return VerifyResult.ok(score=1.0, reason="code executes without error (run_only)")
            return VerifyResult.fail(
                reason="no test cases provided; pass test_cases/expected, or run_only=True to only check that code runs",
                got=code[:200],
                mismatch_type="no_test_cases",
            )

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
