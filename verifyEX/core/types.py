from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Diagnosis:
    summary: str
    expected: Any = None
    got: Any = None
    mismatch_type: str = "unknown"
    evidence: list[str] = field(default_factory=list)
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence}")

    def to_dict(self) -> dict:
        return {
            "summary": self.summary,
            "expected": self.expected,
            "got": self.got,
            "mismatch_type": self.mismatch_type,
            "evidence": self.evidence,
            "confidence": self.confidence,
        }


@dataclass
class VerifyResult:
    score: float
    passed: bool
    diagnosis: Diagnosis
    verifier_id: str = ""
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"score must be in [0.0, 1.0], got {self.score}")

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "passed": self.passed,
            "diagnosis": self.diagnosis.to_dict(),
            "verifier_id": self.verifier_id,
            "latency_ms": self.latency_ms,
        }

    @classmethod
    def fail(cls, reason: str, expected: Any = None, got: Any = None,
             mismatch_type: str = "wrong_answer", verifier_id: str = "") -> "VerifyResult":
        return cls(
            score=0.0,
            passed=False,
            diagnosis=Diagnosis(
                summary=reason,
                expected=expected,
                got=got,
                mismatch_type=mismatch_type,
                evidence=[reason],
            ),
            verifier_id=verifier_id,
        )

    @classmethod
    def ok(cls, score: float = 1.0, reason: str = "correct",
           verifier_id: str = "") -> "VerifyResult":
        return cls(
            score=score,
            passed=True,
            diagnosis=Diagnosis(
                summary=reason,
                mismatch_type="none",
                evidence=[reason],
            ),
            verifier_id=verifier_id,
        )
