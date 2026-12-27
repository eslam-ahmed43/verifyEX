import builtins
import contextlib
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


def _limit_output(megabytes):
    try:
        import resource

        limit = int(megabytes) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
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
    _limit_output(payload.get("max_output_mb") or 64)

    pristine = dict(builtins.__dict__)

    def restore_builtins():
        current = builtins.__dict__
        for name in list(current):
            if name not in pristine:
                del current[name]
        for name, value in pristine.items():
            if current.get(name, None) is not value:
                current[name] = value

    setup = payload.get("setup") or ""
    sink = open(os.devnull, "w")
    namespace = {}
    if setup:
        try:
            exec(compile(setup, "<verifyEX-setup>", "exec"), namespace)
        except BaseException as exc:
            emit({"status": "runtime_error", "error": f"setup failed: {type(exc).__name__}: {exc}"})
    try:
        compiled = compile(payload["code"], "<verifyEX>", "exec")
    except SyntaxError as exc:
        emit({"status": "syntax_error", "msg": exc.msg, "lineno": exc.lineno})

    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            exec(compiled, namespace)
    except BaseException as exc:
        emit({"status": "runtime_error", "error": f"{type(exc).__name__}: {exc}"})

    restore_builtins()
    builtin_names = set(dir(builtins))
    namespace = {
        name: value
        for name, value in namespace.items()
        if name not in builtin_names or name in ("__name__", "__doc__", "__builtins__")
    }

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
