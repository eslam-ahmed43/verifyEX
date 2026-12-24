from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

from ..core.base import BaseVerifier, acall_any, gather_limited
from ..core.types import VerifyResult

MAX_FINDINGS_IN_SUMMARY = 5


@dataclass
class AuditFinding:
    index: int
    prompt: str
    completion: str
    should_pass: bool
    result: VerifyResult
    expected: Any = None


@dataclass
class AuditReport:
    verifier_id: str
    total: int
    passed: int
    failed: int
    avg_score: float
    avg_latency_ms: float
    mismatch_distribution: dict[str, int]
    reliability_score: float
    low_confidence_count: int
    results: list[VerifyResult] = field(default_factory=list)
    accuracy: float = 0.0
    should_pass_count: int = 0
    should_fail_count: int = 0
    false_negatives: int = 0
    false_positives: int = 0
    findings: list[AuditFinding] = field(default_factory=list)
    by_category: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def false_negative_rate(self) -> float | None:
        if self.should_pass_count == 0:
            return None
        return self.false_negatives / self.should_pass_count

    @property
    def false_positive_rate(self) -> float | None:
        if self.should_fail_count == 0:
            return None
        return self.false_positives / self.should_fail_count

    @property
    def balanced_accuracy(self) -> float | None:
        rates = []
        if self.should_pass_count:
            rates.append(1 - self.false_negatives / self.should_pass_count)
        if self.should_fail_count:
            rates.append(1 - self.false_positives / self.should_fail_count)
        return sum(rates) / len(rates) if rates else None

    def summary(self) -> str:
        lines = [
            f"Verifier     : {self.verifier_id}",
            f"Total cases  : {self.total}",
            f"Passed       : {self.passed} ({100*self.passed/max(self.total,1):.1f}%)",
            f"Failed       : {self.failed}",
            f"Avg score    : {self.avg_score:.4f}",
            f"Avg latency  : {self.avg_latency_ms:.2f} ms",
            f"Reliability  : {self.reliability_score:.4f}",
            f"Low confidence results: {self.low_confidence_count}",
            f"Accuracy vs labels    : {self.accuracy:.4f}",
        ]
        if self.balanced_accuracy is not None:
            lines.append(f"Balanced accuracy     : {self.balanced_accuracy:.4f}")
        if self.total and not self.should_fail_count:
            lines.append(
                "Warning: no should-fail cases, so false positives cannot be measured "
                "(a verifier that accepts everything would score 1.0 here)"
            )
        elif self.total and not self.should_pass_count:
            lines.append(
                "Warning: no should-pass cases, so false negatives cannot be measured "
                "(a verifier that rejects everything would score 1.0 here)"
            )
        if self.should_pass_count:
            lines.append(
                f"False negatives       : {self.false_negatives} of {self.should_pass_count} "
                f"should-pass ({100*self.false_negative_rate:.1f}%)"
            )
        if self.should_fail_count:
            lines.append(
                f"False positives       : {self.false_positives} of {self.should_fail_count} "
                f"should-fail ({100*self.false_positive_rate:.1f}%)"
            )
        if self.by_category:
            lines.append("By category (misjudged / total):")
            for name, stats in sorted(self.by_category.items()):
                lines.append(f"  {name}: {stats['misjudged']} / {stats['total']}")
        lines.append("Mismatch types:")
        for mtype, count in sorted(self.mismatch_distribution.items(), key=lambda x: -x[1]):
            lines.append(f"  {mtype}: {count}")
        if self.findings:
            lines.append(f"Misjudged cases ({len(self.findings)}):")
            for f in self.findings[:MAX_FINDINGS_IN_SUMMARY]:
                expected = "PASS" if f.should_pass else "FAIL"
                got = "PASS" if f.result.passed else "FAIL"
                lines.append(
                    f"  #{f.index} should {expected}, got {got}: {f.completion[:50]!r}"
                )
            if len(self.findings) > MAX_FINDINGS_IN_SUMMARY:
                lines.append(f"  ... and {len(self.findings) - MAX_FINDINGS_IN_SUMMARY} more")
        return "\n".join(lines)


def _label(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"should_pass must be True or False, got {value!r}; "
        "a string such as 'false' is not accepted because it would silently be read as True"
    )


def _failed_to_run(error: BaseException) -> VerifyResult:
    return VerifyResult.fail(
        reason=f"the verifier raised {type(error).__name__}: {str(error)[:200]}",
        mismatch_type="verifier_error",
    )


def _normalize_case(case: Any) -> tuple[str, str, bool, Any]:
    if isinstance(case, dict):
        return (
            str(case["prompt"]),
            str(case["completion"]),
            _label(case.get("should_pass", True)),
            case.get("expected"),
        )
    if len(case) == 2:
        return str(case[0]), str(case[1]), True, None
    if len(case) == 3:
        return str(case[0]), str(case[1]), _label(case[2]), None
    if len(case) == 4:
        return str(case[0]), str(case[1]), _label(case[2]), case[3]
    raise ValueError(
        "a case must be (prompt, completion), (prompt, completion, should_pass) "
        "or (prompt, completion, should_pass, expected)"
    )


def _categories(test_cases: Sequence[Any]) -> list:
    return [c.get("category") if isinstance(c, dict) else None for c in test_cases]


class AuditEngine:
    def __init__(self, confidence_threshold: float = 0.8) -> None:
        self.confidence_threshold = confidence_threshold

    def run(
        self,
        verifier: BaseVerifier,
        test_cases: Sequence[Any],
    ) -> AuditReport:
        cases = [_normalize_case(c) for c in test_cases]
        results = []
        for p, c, _, x in cases:
            try:
                results.append(verifier(p, c) if x is None else verifier(p, c, expected=x))
            except Exception as error:
                results.append(_failed_to_run(error))
        return self._report(verifier, cases, results, _categories(test_cases))

    async def arun(
        self,
        verifier: Any,
        test_cases: Sequence[Any],
        concurrency: int = 8,
    ) -> AuditReport:
        cases = [_normalize_case(c) for c in test_cases]
        async def one(p, c, x):
            try:
                return await acall_any(verifier, p, c, x)
            except Exception as error:
                return _failed_to_run(error)

        results = await gather_limited([one(p, c, x) for p, c, _, x in cases], concurrency)
        return self._report(verifier, cases, results, _categories(test_cases))

    def _report(self, verifier: Any, cases: list, results: list, categories: list | None = None) -> AuditReport:
        passed = sum(1 for r in results if r.passed)
        scores = [r.score for r in results]
        latencies = [r.latency_ms for r in results]
        mismatch_counts: Counter = Counter(r.diagnosis.mismatch_type for r in results)
        low_conf = sum(1 for r in results if r.diagnosis.confidence < self.confidence_threshold)

        should_pass_count = sum(1 for _, _, s, _ in cases if s)
        should_fail_count = len(cases) - should_pass_count
        findings: list[AuditFinding] = []
        false_negatives = 0
        false_positives = 0
        for i, ((prompt, completion, should_pass, expected), result) in enumerate(zip(cases, results)):
            if result.passed == should_pass:
                continue
            if should_pass:
                false_negatives += 1
            else:
                false_positives += 1
            findings.append(AuditFinding(i, prompt, completion, should_pass, result, expected))

        by_category: dict[str, dict[str, int]] = {}
        wrong_indexes = {f.index for f in findings}
        for i, name in enumerate(categories or []):
            if name is None:
                continue
            stats = by_category.setdefault(str(name), {"total": 0, "misjudged": 0})
            stats["total"] += 1
            stats["misjudged"] += int(i in wrong_indexes)

        total = len(results)
        avg_score = sum(scores) / len(scores) if scores else 0.0
        accuracy = (total - len(findings)) / total if total else 0.0
        low_conf_penalty = low_conf / total if total else 0.0
        reliability = round(accuracy * (1 - 0.2 * low_conf_penalty), 4)

        return AuditReport(
            verifier_id=verifier.id,
            total=total,
            passed=passed,
            failed=total - passed,
            avg_score=round(avg_score, 4),
            avg_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            mismatch_distribution=dict(mismatch_counts),
            reliability_score=reliability,
            low_confidence_count=low_conf,
            results=results,
            accuracy=round(accuracy, 4),
            should_pass_count=should_pass_count,
            should_fail_count=should_fail_count,
            false_negatives=false_negatives,
            false_positives=false_positives,
            findings=findings,
            by_category=by_category,
        )
