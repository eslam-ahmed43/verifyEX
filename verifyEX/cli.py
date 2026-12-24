from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import sys
import uuid
from pathlib import Path

from .audit import AuditEngine, math_cases, fuzz_math_cases, fuzz_code_cases
from .core import BaseVerifier
from .registry import VerifierRegistry
from .verifiers import CodeVerifier, MathVerifier

BUILTIN = {
    "math": MathVerifier,
    "code": CodeVerifier,
}


def _package_version() -> str:
    try:
        from importlib.metadata import version

        return version("verifyEX")
    except Exception:
        return "unknown"


def split_target(spec: str) -> tuple[str, str]:
    head, sep, tail = spec.rpartition(":")
    if not sep or "/" in tail or "\\" in tail or not head:
        return spec, ""
    return head, tail


def _load_from_file(spec: str) -> BaseVerifier:
    path_part, class_name = split_target(spec)
    path = Path(path_part).expanduser().resolve()
    if not path.is_file():
        raise SystemExit(f"error: file not found: {path}")

    module_name = f"_verifyex_user_{uuid.uuid4().hex}"
    module_spec = importlib.util.spec_from_file_location(module_name, path)
    if module_spec is None or module_spec.loader is None:
        raise SystemExit(f"error: cannot import {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    sys.path.insert(0, str(path.parent))
    try:
        module_spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))

    candidates = {
        name: obj
        for name, obj in vars(module).items()
        if inspect.isclass(obj)
        and issubclass(obj, BaseVerifier)
        and obj is not BaseVerifier
        and not inspect.isabstract(obj)
        and obj.__module__ == module_name
    }

    if class_name:
        if class_name not in candidates:
            found = ", ".join(sorted(candidates)) or "none"
            raise SystemExit(
                f"error: class '{class_name}' not found in {path.name} (found: {found})"
            )
        return candidates[class_name]()

    if not candidates:
        raise SystemExit(f"error: no BaseVerifier subclass found in {path.name}")
    if len(candidates) > 1:
        names = ", ".join(sorted(candidates))
        raise SystemExit(
            f"error: several verifiers in {path.name} ({names}); use {path.name}:ClassName"
        )
    return next(iter(candidates.values()))()


def resolve_verifier(target: str, registry_dir: str | None) -> BaseVerifier:
    if target in BUILTIN:
        return BUILTIN[target]()

    path_part = split_target(target)[0]
    if path_part.endswith(".py") or Path(path_part).is_file():
        return _load_from_file(target)

    registry = VerifierRegistry(registry_dir) if registry_dir else VerifierRegistry()
    try:
        return registry.pull(target)
    except KeyError:
        raise SystemExit(
            f"error: '{target}' is not a built-in verifier, a .py file, or a registry entry"
        )


def load_cases(path: str) -> list[tuple[str, str, bool, object]]:
    file = Path(path).expanduser()
    if not file.is_file():
        raise SystemExit(f"error: cases file not found: {file}")

    text = file.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise SystemExit(f"error: cases file is empty: {file}")

    try:
        if text.startswith("["):
            rows = json.loads(text)
        else:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    except json.JSONDecodeError as exc:
        raise SystemExit(f"error: invalid JSON in {file}: {exc}")

    cases: list[dict] = []
    for i, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or "prompt" not in row or "completion" not in row:
            raise SystemExit(
                f"error: case {i} in {file.name} needs 'prompt' and 'completion' fields"
            )
        should_pass = row.get("should_pass", True)
        if not isinstance(should_pass, bool):
            raise SystemExit(f"error: case {i} in {file.name}: 'should_pass' must be true or false")
        cases.append(
            {
                "prompt": str(row["prompt"]),
                "completion": str(row["completion"]),
                "should_pass": should_pass,
                "expected": row.get("expected"),
                "category": row.get("category"),
            }
        )
    return cases


def cmd_audit(args: argparse.Namespace) -> int:
    verifier = resolve_verifier(args.target, args.registry_dir)
    cases = load_cases(args.cases)
    report = AuditEngine().run(verifier, cases)

    if args.json:
        payload = {
            "verifier": report.verifier_id,
            "total": report.total,
            "passed": report.passed,
            "failed": report.failed,
            "avg_score": report.avg_score,
            "avg_latency_ms": report.avg_latency_ms,
            "reliability": report.reliability_score,
            "accuracy": report.accuracy,
            "false_negatives": report.false_negatives,
            "false_positives": report.false_positives,
            "false_negative_rate": report.false_negative_rate,
            "false_positive_rate": report.false_positive_rate,
            "low_confidence": report.low_confidence_count,
            "mismatch_types": report.mismatch_distribution,
            "misjudged": [
                {
                    "index": f.index,
                    "should_pass": f.should_pass,
                    "completion": f.completion[:200],
                    "summary": f.result.diagnosis.summary,
                }
                for f in report.findings
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(report.summary())

    if args.min_reliability is not None and report.reliability_score < args.min_reliability:
        print(
            f"FAIL: reliability {report.reliability_score:.4f} "
            f"< required {args.min_reliability:.4f}",
            file=sys.stderr,
        )
        return 1
    return 0


def cmd_cases(args: argparse.Namespace) -> int:
    try:
        if args.kind == "code-fuzz":
            if not args.problems:
                raise ValueError("code-fuzz needs --problems FILE.jsonl with solution and tests per line")
            rows = [
                json.loads(line)
                for line in Path(args.problems).expanduser().read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            cases = fuzz_code_cases(rows, seed=args.seed)
            lines = [json.dumps(case) for case in cases]
        elif not args.answers:
            raise ValueError("this kind needs --answers")
        elif args.kind == "math-fuzz":
            cases = fuzz_math_cases(args.answers, seed=args.seed)
            lines = [json.dumps(case) for case in cases]
        else:
            cases = math_cases(args.answers)
            lines = [
                json.dumps({"prompt": p, "completion": c, "should_pass": ok, "expected": e})
                for p, c, ok, e in cases
            ]
    except ValueError as exc:
        raise SystemExit(f"error: {exc}")
    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).expanduser().write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {len(cases)} cases to {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    verifier = resolve_verifier(args.target, args.registry_dir)
    expected = args.expected
    if expected is not None and expected.lstrip().startswith("["):
        try:
            expected = json.loads(expected)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"error: --expected looks like JSON but is invalid: {exc}")
    result = verifier(args.prompt, args.completion, expected=expected)

    if args.json:
        print(
            json.dumps(
                {
                    "verifier": result.verifier_id,
                    "score": result.score,
                    "passed": result.passed,
                    "summary": result.diagnosis.summary,
                    "mismatch_type": result.diagnosis.mismatch_type,
                    "confidence": result.diagnosis.confidence,
                    "latency_ms": round(result.latency_ms, 3),
                },
                indent=2,
            )
        )
    else:
        status = "PASS" if result.passed else "FAIL"
        print(f"{status}  score={result.score:.4f}  {result.diagnosis.summary}")
    return 0 if result.passed else 1


def cmd_list(args: argparse.Namespace) -> int:
    registry = VerifierRegistry(args.registry_dir) if args.registry_dir else VerifierRegistry()
    entries = registry.list_verifiers(tag=args.tag)
    if not entries:
        print("registry is empty")
        return 0
    for e in entries:
        tags = ",".join(e.tags)
        print(f"{e.name}  v{e.version}  by {e.author}  [{tags}]  {e.description}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verifyex",
        description="Audit, run and manage verifiers for LLM training and evaluation.",
    )
    parser.add_argument("--version", action="version", version=f"verifyex {_package_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    target_help = "built-in name (math, code), path/to/file.py[:Class], or registry name"

    p_audit = sub.add_parser("audit", help="measure the reliability of a verifier")
    p_audit.add_argument("target", help=target_help)
    p_audit.add_argument("--cases", required=True, help="JSON or JSONL file of prompt/completion pairs")
    p_audit.add_argument("--json", action="store_true", help="print the report as JSON")
    p_audit.add_argument("--min-reliability", type=float, default=None,
                         help="exit with code 1 if reliability is below this value")
    p_audit.add_argument("--registry-dir", default=None)
    p_audit.set_defaults(func=cmd_audit)

    p_cases = sub.add_parser(
        "cases",
        help="generate labeled audit cases: equivalent correct answers and plausible wrong ones",
    )
    p_cases.add_argument("kind", choices=["math", "math-fuzz", "code-fuzz"])
    p_cases.add_argument("--seed", type=int, default=0, help="seed for math-fuzz")
    p_cases.add_argument("--answers", nargs="+", default=None, help="correct numeric answers, e.g. 42 3.5 1000")
    p_cases.add_argument("--problems", default=None, help="JSONL of {solution, tests[, entry]} for code-fuzz")
    p_cases.add_argument("--out", default=None, help="output file (JSONL); prints to stdout if omitted")
    p_cases.set_defaults(func=cmd_cases)

    p_verify = sub.add_parser("verify", help="run a verifier on a single prompt and completion")
    p_verify.add_argument("target", help=target_help)
    p_verify.add_argument("--prompt", required=True)
    p_verify.add_argument("--completion", required=True)
    p_verify.add_argument("--expected", default=None, help="reference answer, or a JSON list of tests for code")
    p_verify.add_argument("--json", action="store_true")
    p_verify.add_argument("--registry-dir", default=None)
    p_verify.set_defaults(func=cmd_verify)

    p_list = sub.add_parser("list", help="list verifiers in the local registry")
    p_list.add_argument("--tag", default=None)
    p_list.add_argument("--registry-dir", default=None)
    p_list.set_defaults(func=cmd_list)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
