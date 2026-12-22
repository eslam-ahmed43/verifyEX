import contextlib
import io
import json
import os
import sys


def _limit_memory(megabytes):
    try:
        import resource

        limit = int(megabytes) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except Exception:
        pass


def main():
    payload = json.loads(sys.stdin.read())
    out = sys.stdout
    marker = payload["marker"]

    def emit(obj):
        out.write(marker + json.dumps(obj) + "\n")
        out.flush()
        os._exit(0)

    if payload.get("memory_limit_mb"):
        _limit_memory(payload["memory_limit_mb"])

    setup = payload.get("setup") or ""
    try:
        compiled = compile(setup + ("\n" if setup else "") + payload["code"], "<verifyEX>", "exec")
    except SyntaxError as exc:
        emit({"status": "syntax_error", "msg": exc.msg, "lineno": exc.lineno})

    namespace = {}
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            exec(compiled, namespace)
    except BaseException as exc:
        emit({"status": "runtime_error", "error": f"{type(exc).__name__}: {exc}"})

    cases = []
    for stmt in payload.get("stmts", []):
        label = stmt if len(stmt) <= 120 else stmt[:117] + "..."
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                exec(compile(stmt, "<verifyEX-test>", "exec"), namespace)
            cases.append({"call": label, "expected": "no exception", "status": "pass"})
        except AssertionError as exc:
            cases.append({"call": label, "expected": "no exception", "status": "fail",
                          "result": ("AssertionError: " + str(exc))[:200]})
        except BaseException as exc:
            cases.append({"call": label, "expected": "no exception", "status": "error",
                          "error": f"{type(exc).__name__}: {exc}"[:200]})
    for call, expected in payload["cases"]:
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                result = eval(call, namespace)
            if str(result).strip() == str(expected).strip():
                cases.append({"call": call, "expected": expected, "status": "pass"})
            else:
                cases.append({"call": call, "expected": expected, "status": "fail",
                              "result": repr(result)[:200]})
        except BaseException as exc:
            cases.append({"call": call, "expected": expected, "status": "error",
                          "error": f"{type(exc).__name__}: {exc}"[:200]})

    emit({"status": "ok", "cases": cases})


main()
