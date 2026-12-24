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
from ..core.version import PACKAGE_VERSION
from ..core.types import Diagnosis, VerifyResult

_RUNNER = Path(__file__).with_name("_code_runner.py")
_TAIL_BYTES = 1_000_000
_SAFE_ENV = (
    "PATH", "SYSTEMROOT", "SystemRoot", "WINDIR", "TEMP", "TMP", "TMPDIR",
    "LANG", "LC_ALL", "LC_CTYPE", "PYTHONIOENCODING", "PYTHONUTF8",
)


def _validated(outcome, expected_count: int, returncode) -> dict:
    """Turn anything unexpected in the runner's report into a crash instead of an exception."""
    bad = {"status": "crash", "returncode": returncode, "malformed": True}
    if not isinstance(outcome, dict):
        return bad
    status = outcome.get("status")
    if status == "timeout" or status == "crash":
        return outcome
    if status == "syntax_error":
        return {"status": status, "msg": str(outcome.get("msg")), "lineno": outcome.get("lineno")}
    if status == "runtime_error":
        return {"status": status, "error": str(outcome.get("error"))[:300]}
    if status != "ok":
        return bad
    cases = outcome.get("cases")
    if not isinstance(cases, list) or len(cases) != expected_count:
        return bad
    clean = []
    for case in cases:
        if not isinstance(case, dict) or case.get("status") not in ("pass", "fail", "error"):
            return bad
        clean.append(
            {
                "call": str(case.get("call"))[:200],
                "expected": str(case.get("expected"))[:200],
                "status": case["status"],
                "result": str(case.get("result"))[:200],
                "error": str(case.get("error"))[:200],
            }
        )
    return {"status": "ok", "cases": clean}


_FENCE = re.compile(r"```[ \t]*([\w+#.-]*)[^\n]*\n(.*?)(?:```|\Z)", re.DOTALL)
_PYTHON_TAGS = {"", "python", "py", "python3", "py3", "python2", "pycon"}
_DEFINES = re.compile(r"^\s*(?:async\s+def|def|class)\s+\w+", re.MULTILINE)


def _extract_code(text: str) -> str:
    text = text.replace("\r\n", "\n")
    blocks = [
        body.strip()
        for tag, body in _FENCE.findall(text)
        if tag.lower() in _PYTHON_TAGS and body.strip()
    ]
    if not blocks:
        return text.strip()
    for block in blocks:
        if _DEFINES.search(block):
            return block
    return blocks[0]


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
    version = PACKAGE_VERSION
    threshold = 1.0

    def __init__(
        self,
        test_cases: list | None = None,
        timeout: float = 5.0,
        memory_limit_mb: int | None = 2048,
        run_only: bool = False,
        setup: str = "",
        inherit_env: bool = False,
        max_output_mb: int = 64,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        pairs: list[tuple[str, str]] = []
        self.assert_tests: list[str] = []
        for item in test_cases or []:
            if isinstance(item, str):
                self.assert_tests.append(item)
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                pairs.append((str(item[0]), str(item[1])))
            else:
                raise ValueError(
                    "each test case must be an assert statement (str) or a (call, expected) pair, got %r" % (item,)
                )
        self.test_cases = pairs
        self.timeout = timeout
        self.memory_limit_mb = memory_limit_mb
        self.run_only = run_only
        self.setup = setup
        self.inherit_env = inherit_env
        self.max_output_mb = max_output_mb

    @property
    def uses_expected(self) -> bool:
        return not (self.test_cases or self.assert_tests or self.run_only)

    def _child_env(self) -> dict[str, str]:
        if self.inherit_env:
            return dict(os.environ)
        return {name: os.environ[name] for name in _SAFE_ENV if name in os.environ}

    def _run(self, code: str, test_cases: list[tuple[str, str]], stmts: list[str] | None = None) -> dict:
        marker = f"@@verifyEX-{uuid.uuid4().hex}@@"
        payload = json.dumps(
            {
                "code": code,
                "cases": [[str(c), str(e)] for c, e in test_cases],
                "stmts": [str(t) for t in (stmts or [])],
                "marker": marker,
                "memory_limit_mb": self.memory_limit_mb,
                "max_output_mb": self.max_output_mb,
                "setup": self.setup,
            }
        )
        expected_count = len(test_cases) + len(stmts or [])
        with tempfile.TemporaryDirectory(prefix="verifyex-run-", ignore_cleanup_errors=True) as control, \
                tempfile.TemporaryDirectory(prefix="verifyex-", ignore_cleanup_errors=True) as workdir:
            stdin_path = Path(control) / "in.json"
            stdout_path = Path(control) / "out.txt"
            stdin_path.write_text(payload, encoding="utf-8")
            kwargs: dict = {}
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True
            with open(stdin_path, "rb") as stdin_file, open(stdout_path, "wb") as stdout_file:
                proc = subprocess.Popen(
                    [sys.executable, "-E", "-P", str(_RUNNER)],
                    stdin=stdin_file,
                    stdout=stdout_file,
                    stderr=subprocess.DEVNULL,
                    cwd=workdir,
                    env=self._child_env(),
                    **kwargs,
                )
                try:
                    proc.wait(timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    _kill_tree(proc)
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
                    return {"status": "timeout"}
                _kill_tree(proc)

            try:
                size = stdout_path.stat().st_size
                with open(stdout_path, "rb") as handle:
                    handle.seek(max(0, size - _TAIL_BYTES))
                    tail = handle.read().decode("utf-8", errors="replace")
            except OSError:
                tail = ""

        for line in reversed(tail.splitlines()):
            if line.startswith(marker):
                try:
                    outcome = json.loads(line[len(marker):])
                except ValueError:
                    break
                return _validated(outcome, expected_count, proc.returncode)
        return {"status": "crash", "returncode": proc.returncode}

    def verify(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        stmts: list[str] = []
        if expected is None:
            test_cases, stmts = self.test_cases, list(self.assert_tests)
        elif isinstance(expected, str):
            test_cases, stmts = [], [expected]
        else:
            items = list(expected)
            stmts = [t for t in items if isinstance(t, str)]
            test_cases = []
            for i in items:
                if isinstance(i, str):
                    continue
                if not (isinstance(i, (tuple, list)) and len(i) == 2):
                    raise ValueError("each expected item must be an assert string or a (call, expected) pair")
                test_cases.append((str(i[0]), str(i[1])))
        code = _extract_code(completion)
        outcome = self._run(code, test_cases, stmts)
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

        if not test_cases and not stmts:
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

        total = len(test_cases) + len(stmts)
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
