from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

from ..core.base import BaseVerifier
from ..core.types import Diagnosis, VerifyResult

MAX_PARTIAL_SCORE = 0.99
_NUMBER = r"([-+]?\d*\.?\d+)"
_TRAILING = r"[\s.!*$)\]}]*$"
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_LATEX_JOIN = re.compile(r"\\[,!;:]")
_LATEX_NOISE = re.compile(
    r"\\\\|\\[()\[\]]|\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})?|\\hline|\\ |\$+|&"
)
_NOT_AN_EXPRESSION = r"(?!\s*(?:[-+*/^\u00d7]|\\times|\\cdot|\\div)|\.?\d)"
_PATTERNS = [
    re.compile(r"\\boxed\{\s*" + _NUMBER + r"\s*\}"),
    re.compile(r"<answer>\s*" + _NUMBER + r"[\s.]*</answer>", re.IGNORECASE),
    re.compile(r"####\s*" + _NUMBER),
    re.compile(r"answer\s*(?:is\s*)?[:=]?\s*" + _NUMBER, re.IGNORECASE),
    re.compile(r"=\s*" + _NUMBER + _TRAILING, re.MULTILINE),
    re.compile(_NUMBER + _TRAILING, re.MULTILINE),
    re.compile(r"=\s*" + _NUMBER + _NOT_AN_EXPRESSION),
]


def _normalize(text: str) -> str:
    text = _LATEX_JOIN.sub("", text)
    return _LATEX_NOISE.sub(" ", text)


def _extract_number(text: str) -> str | None:
    text = _THOUSANDS.sub("", _normalize(text))
    for pattern in _PATTERNS:
        matches = list(pattern.finditer(text))
        if matches:
            return matches[-1].group(1).strip()
    return None


def _to_decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


class MathVerifier(BaseVerifier):
    id = "math_verifier"
    version = "0.2.0"
    threshold = 1.0

    def __init__(
        self,
        rel_tol: float = 1e-9,
        abs_tol: float = 0.0,
        partial_credit: bool = False,
    ) -> None:
        if rel_tol < 0 or abs_tol < 0:
            raise ValueError("tolerances must not be negative")
        self.partial_credit = partial_credit
        self.rel_tol = Decimal(str(rel_tol))
        self.abs_tol = Decimal(str(abs_tol))

    def _equal(self, expected: Decimal, got: Decimal) -> bool:
        if expected == got:
            return True
        allowed = max(self.rel_tol * max(abs(expected), abs(got)), self.abs_tol)
        return abs(expected - got) <= allowed

    def verify(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        if expected is not None:
            expected_raw = _extract_number(str(expected))
        else:
            expected_raw = _extract_number(prompt)
        got_raw = _extract_number(completion)

        if expected_raw is None:
            return VerifyResult(
                score=0.0,
                passed=False,
                diagnosis=Diagnosis(
                    summary="could not extract expected answer",
                    mismatch_type="parse_error",
                    evidence=["no numeric answer found in expected/prompt"],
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

        expected = _to_decimal(expected_raw)
        got = _to_decimal(got_raw)
        if expected is None or got is None:
            return VerifyResult.fail(
                reason="answer mismatch",
                expected=expected_raw,
                got=got_raw,
                mismatch_type="wrong_answer",
            )

        if self._equal(expected, got):
            return VerifyResult.ok(score=1.0, reason=f"correct: {got_raw}")

        rel_error = float(abs(expected - got) / (abs(expected) + Decimal("1e-9")))
        partial = min(max(0.0, 1.0 - rel_error), MAX_PARTIAL_SCORE) if self.partial_credit else 0.0
        mtype = "off_by_one" if abs(expected - got) == 1 else "wrong_value"
        return VerifyResult(
            score=round(partial, 4),
            passed=False,
            diagnosis=Diagnosis(
                summary="wrong numeric answer",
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
