from __future__ import annotations
import asyncio
import time
from dataclasses import dataclass
from ..core.base import BaseVerifier, accepts_expected, acall_any
from ..core.types import VerifyResult, Diagnosis


@dataclass
class WeightedVerifier:
    verifier: BaseVerifier
    weight: float = 1.0
    gate: bool = False


class VerifierPipeline:
    def __init__(self, steps: list[WeightedVerifier]) -> None:
        for s in steps:
            if s.weight < 0:
                raise ValueError("weights must not be negative")
        total = sum(s.weight for s in steps if not s.gate)
        if total == 0:
            raise ValueError("pipeline must have at least one non-gate verifier")
        self._steps = steps
        self._total_weight = total

    def _stamp(self, result: VerifyResult, started: float) -> VerifyResult:
        result.latency_ms = (time.perf_counter() - started) * 1000
        result.verifier_id = self.id
        return result

    def __call__(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        started = time.perf_counter()
        evidence: list[str] = []
        weighted_score = 0.0

        for step in self._steps:
            if expected is not None and accepts_expected(step.verifier):
                result = step.verifier(prompt, completion, expected=expected)
            else:
                result = step.verifier(prompt, completion)
            vid = step.verifier.id

            if step.gate and not result.passed:
                return self._stamp(self._gate_failure(vid, result, evidence), started)

            if not step.gate:
                weighted_score += result.score * (step.weight / self._total_weight)

            evidence.append(
                f"[{vid}] score={result.score:.3f} — {result.diagnosis.summary}"
            )

        return self._stamp(self._finish(weighted_score, evidence), started)

    def _gate_failure(self, vid, result, evidence) -> VerifyResult:
        return VerifyResult(
            score=0.0,
            passed=False,
            diagnosis=Diagnosis(
                summary=f"gate '{vid}' failed — pipeline stopped",
                expected=None,
                got=None,
                mismatch_type="gate_failure",
                evidence=[f"gate: {result.diagnosis.summary}"] + evidence,
                confidence=result.diagnosis.confidence,
            ),
        )

    def _finish(self, weighted_score, evidence) -> VerifyResult:
        final_score = round(weighted_score, 4)
        threshold = min(s.verifier.threshold for s in self._steps if not s.gate)
        passed = final_score >= threshold
        return VerifyResult(
            score=final_score,
            passed=passed,
            diagnosis=Diagnosis(
                summary="pipeline complete",
                mismatch_type="none" if passed else "composite_fail",
                evidence=evidence,
                confidence=1.0,
            ),
        )

    async def acall(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        started = time.perf_counter()
        evidence: list[str] = []
        weighted_score = 0.0
        pending: list[WeightedVerifier] = []

        async def flush() -> None:
            nonlocal weighted_score
            if not pending:
                return
            results = await asyncio.gather(
                *(acall_any(s.verifier, prompt, completion, expected) for s in pending)
            )
            for step, result in zip(pending, results):
                weighted_score += result.score * (step.weight / self._total_weight)
                evidence.append(
                    f"[{step.verifier.id}] score={result.score:.3f} — {result.diagnosis.summary}"
                )
            pending.clear()

        for step in self._steps:
            if not step.gate:
                pending.append(step)
                continue
            await flush()
            result = await acall_any(step.verifier, prompt, completion, expected)
            if not result.passed:
                return self._stamp(self._gate_failure(step.verifier.id, result, evidence), started)
            evidence.append(
                f"[{step.verifier.id}] score={result.score:.3f} — {result.diagnosis.summary}"
            )
        await flush()
        return self._stamp(self._finish(weighted_score, evidence), started)

    @property
    def uses_expected(self) -> bool:
        return any(getattr(s.verifier, "uses_expected", True) for s in self._steps)

    @property
    def id(self) -> str:
        return "pipeline"

    @property
    def threshold(self) -> float:
        return min(s.verifier.threshold for s in self._steps if not s.gate)
