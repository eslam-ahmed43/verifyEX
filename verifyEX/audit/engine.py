from __future__ import annotations
from dataclasses import dataclass, field
from collections import Counter
from ..core.base import BaseVerifier
from ..core.types import VerifyResult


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
            f"Mismatch types:",
        ]
        for mtype, count in sorted(self.mismatch_distribution.items(), key=lambda x: -x[1]):
            lines.append(f"  {mtype}: {count}")
        return "\n".join(lines)


class AuditEngine:
    def __init__(self, confidence_threshold: float = 0.8) -> None:
        self.confidence_threshold = confidence_threshold

    def run(
        self,
        verifier: BaseVerifier,
        test_cases: list[tuple[str, str]],
    ) -> AuditReport:
        results = verifier.batch_verify(test_cases)

        passed = sum(1 for r in results if r.passed)
        scores = [r.score for r in results]
        latencies = [r.latency_ms for r in results]
        mismatch_counts: Counter = Counter(r.diagnosis.mismatch_type for r in results)
        low_conf = sum(1 for r in results if r.diagnosis.confidence < self.confidence_threshold)

        avg_score = sum(scores) / len(scores) if scores else 0.0
        pass_rate = passed / len(results) if results else 0.0
        low_conf_penalty = low_conf / len(results) if results else 0.0
        reliability = round(pass_rate * (1 - 0.2 * low_conf_penalty), 4)

        return AuditReport(
            verifier_id=verifier.id,
            total=len(results),
            passed=passed,
            failed=len(results) - passed,
            avg_score=round(avg_score, 4),
            avg_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            mismatch_distribution=dict(mismatch_counts),
            reliability_score=reliability,
            low_confidence_count=low_conf,
            results=results,
        )
