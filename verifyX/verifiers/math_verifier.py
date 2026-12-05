from __future__ import annotations
import re
from ..core.base import BaseVerifier
from ..core.types import VerifyResult, Diagnosis


def _extract_number(text: str) -> str | None:
    text = text.replace(",", "")
    patterns = [
        r"####\s*([-+]?\d*\.?\d+)",
        r"answer[:\s]+(?:is\s+)?([-+]?\d*\.?\d+)",
        r"=\s*([-+]?\d*\.?\d+)\s*$",
        r"([-+]?\d*\.?\d+)\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return match.group(1).strip()
    return None


def _normalize(value: str) -> str:
    try:
        return str(float(value))
    except ValueError:
        return value.strip().lower()


class MathVerifier(BaseVerifier):
    id = "math_verifier"
    version = "0.1.0"
    threshold = 1.0

    def verify(self, prompt: str, completion: str) -> VerifyResult:
        expected_raw = _extract_number(prompt)
        got_raw = _extract_number(completion)

        if expected_raw is None:
            return VerifyResult(
                score=0.0,
                passed=False,
                diagnosis=Diagnosis(
                    summary="could not extract expected answer from prompt",
                    mismatch_type="parse_error",
                    evidence=["no numeric answer found in prompt"],
                    confidence=0.9,
                ),
            )

        if got_raw is None:
            return VerifyResult(
                score=0.0,
                passed=False,
                diagnosis=Diagnosis(
                    summary="model did not produce a numeric answer",
                    expected=expected_raw,
                    got=None,
                    mismatch_type="no_answer",
                    evidence=["no number found in completion"],
                    confidence=0.95,
                ),
            )

        expected_norm = _normalize(expected_raw)
        got_norm = _normalize(got_raw)

        if expected_norm == got_norm:
            return VerifyResult.ok(
                score=1.0,
                reason=f"correct: {got_raw}",
            )

        try:
            exp_f = float(expected_norm)
            got_f = float(got_norm)
            rel_error = abs(exp_f - got_f) / (abs(exp_f) + 1e-9)
            if rel_error < 0.001:
                return VerifyResult.ok(score=1.0, reason=f"correct within tolerance: {got_raw}")
            partial = max(0.0, 1.0 - rel_error)
            mtype = "off_by_one" if abs(exp_f - got_f) == 1 else "wrong_value"
            return VerifyResult(
                score=round(partial, 4),
                passed=False,
                diagnosis=Diagnosis(
                    summary=f"wrong numeric answer",
                    expected=expected_raw,
                    got=got_raw,
                    mismatch_type=mtype,
                    evidence=[
                        f"expected {expected_raw}, got {got_raw}",
                        f"relative error: {rel_error:.4f}",
                    ],
                    confidence=0.98,
                ),
            )
        except ValueError:
            pass

        return VerifyResult.fail(
            reason=f"answer mismatch",
            expected=expected_raw,
            got=got_raw,
            mismatch_type="wrong_answer",
        )
