from __future__ import annotations

import os
import re
from decimal import Decimal
from fractions import Fraction

from ..core.base import BaseVerifier
from ..core.version import PACKAGE_VERSION
from ..core.types import Diagnosis, VerifyResult

MAX_PARTIAL_SCORE = 0.99
_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_TOKEN = r"(?:" + _NUM + r"\s*/\s*" + _NUM + r"|\\frac\{" + _NUM + r"\}\{" + _NUM + r"\}|" + _NUM + r")"
_UNITS = r"(?:\s*(?:cm|mm|km|kg|mg|ml|lbs|oz|ft|mph|hrs?|mins?|secs?)\b|\s+(?!(?:in|the|of|is|and|to|for|so|that|which|by|with|on|at|as|or)\b)[A-Za-z]{2,}(?:[ /.'\-][A-Za-z]+){0,2})?"
_START = r"(?<![\w{^_.\\/+\-*])"
_SCALE = {"hundred": 2, "thousand": 3, "million": 6, "billion": 9, "trillion": 12}
_SCALE_WORD = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(hundred|thousand|million|billion|trillion)\b|(?<![\w.])(\d+(?:\.\d+)?)k\b",
    re.IGNORECASE,
)
_HEDGE = re.compile(
    r"\b(?:don'?t know|do not know|not sure|unsure|no idea|can'?t (?:say|tell|determine)|cannot (?:say|tell|determine)"
    r"|probably|possibly|perhaps|maybe|might be|might plausibly|could be|plausibly|likely|i guess|guessing|either)\b",
    re.IGNORECASE,
)
_CORRECTION = re.compile(
    r"\b(?:correction|actually|wait|oops|on second thought|i made a mistake|my mistake|i mean|scratch that|let me (?:re-?do|recompute|recalculate)|after (?:re-?checking|recalculating|rechecking))\b",
    re.IGNORECASE,
)
_RETRACT_AFTER = re.compile(r"\s*(?:is|are|was)\s+(?:incorrect|wrong|false|not\s+(?:correct|right)|invalid)\b", re.IGNORECASE)
_ADJACENT_BEFORE = re.compile(r"\d[ \t]+$")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_LATEX_JOIN = re.compile(r"\\[,!;:]")
_LATEX_NOISE = re.compile(
    r"\\\\|\\[()\[\]]|\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})?|\\hline|\\ |\$+|&"
)
_TEXT_CMD = re.compile(r"\\(?:text|textbf|textit|mathrm|mbox|mathbf)\s*\{[^{}]*\}")
_DEGREE = re.compile(r"\^\s*\{?\\circ\}?|\u00b0")
_FRAC_SHORT = re.compile(r"\\frac\s*(\d)\s*(\d)")
_NOT_AN_EXPRESSION = r"(?!\s*(?:[-+*/^=\u00d7\u00f7]|\\times|\\cdot|\\div)\s*[\d(.\\]|\.?\d|\)\s*\d)"
_PURE = re.compile(
    r"(?:[A-Za-z]\w*\s*=\s*|\\approx\s*)?"
    r"(?:(?P<frac>-?)\\frac\{(?P<a>" + _NUM + r")\}\{(?P<b>" + _NUM + r")\}"
    r"|(?P<c>" + _NUM + r")\s*/\s*(?P<d>" + _NUM + r")"
    r"|(?P<n>" + _NUM + r"))\s*%?" + _UNITS + r"[\s.!]*"
)
_LINE_END = re.compile(
    _START + r"(" + _TOKEN + r")\s*%?" + _UNITS + r"[\s.!*)\]}:]*$", re.MULTILINE
)
_ANSWER_TAG = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_HASHES = re.compile(r"####[ \t]*([^\n<]*)")
_ANSWER_IS = re.compile(r"answer\s*(?:is\s*)?[:=]?[ \t]*((?:(?!answer\b)[^\n])*)", re.IGNORECASE)
_RELATION = re.compile(r"(?:<|>|\\neq?|\\[lg]eq?|\\[lg]t|\\equiv|\u2260|\u2264|\u2265)\s*$")
_LAST_EQUALS = re.compile(r"=\s*(" + _TOKEN + r")\s*%?(?=[^\d=]*$)")
_NEGATION = re.compile(r"(?:\bnot|n't|\bno|\bnever)\s+(?:about\s+|equal\s+to\s+|equal\s+|exactly\s+)?$", re.IGNORECASE)
_AMBIGUOUS_AFTER = re.compile(r"\s*(?:(?:or|and|vs\.?|versus|,|/|;)\s*[-+]?\d|\?)|\s+[-+]?\d")
_ALTERNATIVE = re.compile(r"\d\s*(?:,|\bor|\bvs\.?|\bversus|/)\s*$", re.IGNORECASE)
_CONCLUDING = re.compile(r"(?:therefore|thus|so|hence|in conclusion)\b", re.IGNORECASE)
_EXPR_IN_LINE = re.compile(r"\d\s*[*/\u00d7+=^]\s*[\d(]|\d\s+-\s+\d")
_LEADING = re.compile(r"\s*(" + _TOKEN + r")\s*%?" + _NOT_AN_EXPRESSION)
_EQUALS = re.compile(r"=\s*(" + _TOKEN + r")\s*%?" + _NOT_AN_EXPRESSION)
_SYMBOLIC = re.compile(r"[\\^_]|\d[A-Za-z]\b|\b[A-Za-z]\s*[-+*/=(]|[-+*/=]\s*[A-Za-z]\b|\(.*,.*\)")


def _scale(match: re.Match) -> str:
    number = match.group(1) or match.group(3)
    power = 3 if match.group(3) else _SCALE[match.group(2).lower()]
    value = Decimal(number).scaleb(power)
    return format(value, "f").rstrip("0").rstrip(".") if "." in format(value, "f") else format(value, "f")


def _clean(text: str) -> str:
    text = text.replace("\u2212", "-")
    text = _SCALE_WORD.sub(_scale, text)
    text = _LATEX_JOIN.sub("", text)
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = _TEXT_CMD.sub(" ", text)
    text = _DEGREE.sub("", text)
    text = text.replace("\\%", "%").replace("\\$", "").replace("**", "")
    text = _LATEX_NOISE.sub(" ", text)
    text = _FRAC_SHORT.sub(r"\\frac{\1}{\2}", text)
    return _THOUSANDS.sub("", text)


def _last_boxed_span(text: str) -> tuple[str, int, int] | None:
    index = text.rfind("\\boxed")
    if index < 0:
        return None
    brace = text.find("{", index)
    if brace < 0:
        return None
    depth = 0
    for position in range(brace, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1 : position], index, position + 1
    return None


def _last_boxed(text: str) -> str | None:
    span = _last_boxed_span(text)
    return span[0] if span else None


def _parse_pure(text: str) -> Fraction | None:
    match = _PURE.fullmatch(text.strip())
    if match is None:
        return None
    try:
        if match.group("n") is not None:
            return Fraction(match.group("n"))
        if match.group("a") is not None:
            value = Fraction(match.group("a")) / Fraction(match.group("b"))
            return -value if match.group("frac") else value
        return Fraction(match.group("c")) / Fraction(match.group("d"))
    except (ValueError, ZeroDivisionError):
        return None


def _parse_token(token: str) -> Fraction | None:
    return _parse_pure(token)


class _Extracted:
    __slots__ = ("raw", "value", "non_numeric", "unsure", "source")

    def __init__(
        self, raw: str | None, value: Fraction | None, non_numeric: bool = False, unsure: bool = False
    ) -> None:
        self.raw = raw
        self.value = value
        self.non_numeric = non_numeric
        self.unsure = unsure
        self.source: str | None = None


def _line_of(text: str, position: int) -> str:
    start = text.rfind("\n", 0, position) + 1
    end = text.find("\n", position)
    return text[start : end if end >= 0 else len(text)]


def _hedged(text: str, start: int, end: int) -> bool:
    return bool(_HEDGE.search(_line_of(text, start)) or _RETRACT_AFTER.match(text, end))


_SUFFIX_DOUBT = re.compile(
    r"\s*[.,;]?\s*(?:but\s+)?(?:(?:that|this|it)\s+(?:is|was|may be|might be|could be)\s+(?:wrong|incorrect)"
    r"|(?:i\s+)?(?:might|may|could)\s+be\s+wrong|i(?:'m| am)\s+not\s+sure|i\s+guess|unsure)",
    re.IGNORECASE,
)
_PREFIX_ALT = re.compile(r"(?:\bor|\bvs\.?|\bversus|,|/|;)\s*$", re.IGNORECASE)


def _marker_doubtful(text: str, start: int, end: int) -> bool:
    """A hedge, negation, alternative or retraction attached to the marked answer's own sentence."""
    before = text[:start]
    cut = max(before.rfind("\n"), before.rfind(". "), before.rfind("? "), before.rfind("! "))
    prefix = before[cut + 1 :]
    suffix = text[end : end + 90]
    if _HEDGE.search(prefix) or _NEGATION.search(prefix):
        return True
    if _PREFIX_ALT.search(prefix) and re.search(r"\\boxed|\d", prefix):
        return True
    return bool(_RETRACT_AFTER.match(suffix) or _SUFFIX_DOUBT.match(suffix))


def _unsure(raw: str) -> _Extracted:
    return _Extracted(raw.strip(), None, True, True)


def _from_answer_phrase(text: str) -> _Extracted | None:
    for marker in reversed(list(_ANSWER_IS.finditer(text))):
        content = marker.group(1)
        explicit = text[max(0, marker.start() - 6) : marker.start()].lower() == "final "
        hedged_line = bool(_HEDGE.search(_line_of(text, marker.start())))
        value = _parse_pure(content)
        if value is None:
            lead = _LEADING.match(content)
            if lead is not None:
                if _AMBIGUOUS_AFTER.match(content, lead.end(1)) or _RETRACT_AFTER.match(content, lead.end(1)):
                    return _unsure(content)
                value = _parse_pure(lead.group(1))
                content = lead.group(1)
        if value is None and explicit and not _EXPR_IN_LINE.search(content):
            first = re.search(_START + r"(" + _TOKEN + r")", content)
            if first is not None:
                if _AMBIGUOUS_AFTER.match(content, first.end(1)) or _RETRACT_AFTER.match(content, first.end(1)):
                    return _unsure(content)
                value = _parse_pure(first.group(1))
                content = first.group(1)
        if value is not None:
            if hedged_line:
                return _unsure(content)
            return _Extracted(content.strip(), value)
    return None


def _unmarked(text: str) -> _Extracted | None:
    found = _from_answer_phrase(text)
    if found is not None:
        return found
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and _CONCLUDING.match(lines[-1]) and not _EXPR_IN_LINE.search(lines[-1]):
        found_numbers = list(re.finditer(_START + r"(" + _TOKEN + r")", lines[-1]))
        if (
            len(found_numbers) == 1
            and not _RELATION.search(lines[-1][: found_numbers[0].start()])
            and not _NEGATION.search(lines[-1][max(0, found_numbers[0].start() - 14) : found_numbers[0].start()])
            and not _HEDGE.search(lines[-1])
            and not _RETRACT_AFTER.match(lines[-1], found_numbers[0].end())
        ):
            numbers = [found_numbers[0].group(1)]
            value = _parse_pure(numbers[0])
            if value is not None:
                return _Extracted(numbers[0], value)
    if lines:
        last_equals = list(_LAST_EQUALS.finditer(lines[-1]))
        if last_equals and not _RELATION.search(lines[-1][: last_equals[-1].start()]):
            value = _parse_token(last_equals[-1].group(1))
            if value is not None:
                if _HEDGE.search(lines[-1]):
                    return _unsure(last_equals[-1].group(1))
                return _Extracted(last_equals[-1].group(1).strip(), value)
    for pattern in (_LINE_END, _EQUALS):
        for match in reversed(list(pattern.finditer(text))):
            before = text[max(0, match.start() - 14) : match.start()]
            if _RELATION.search(before) or _NEGATION.search(before):
                continue
            if _ALTERNATIVE.search(before) or _ADJACENT_BEFORE.search(before):
                return _unsure(match.group(1))
            if _hedged(text, match.start(), match.end(1)):
                return _unsure(match.group(1))
            token = match.group(1).strip()
            value = _parse_token(token)
            if value is not None:
                return _Extracted(token, value)
            break
    return None


def _extract(text: str) -> _Extracted | None:
    markers: list[tuple[int, str, str, int]] = []
    span = _last_boxed_span(text)
    if span is not None:
        markers.append((span[1], "boxed", span[0], span[2]))
    tags = list(_ANSWER_TAG.finditer(text))
    if tags:
        markers.append((tags[-1].start(), "tag", tags[-1].group(1), tags[-1].end()))
    hashes = list(_HASHES.finditer(text))
    if hashes:
        markers.append((hashes[-1].start(), "hash", hashes[-1].group(1), hashes[-1].end()))
    if not markers:
        cleaned = _clean(text)
        found = _unmarked(cleaned)
        cues = list(_CORRECTION.finditer(cleaned))
        if found is not None and found.value is not None and cues:
            numbers = re.findall(_TOKEN, cleaned[cues[-1].end():])
            if numbers:
                last = _parse_token(numbers[-1].strip())
                if last is None or last != found.value:
                    return _unsure(found.raw or "")
        return found
    position, kind, content, end = max(markers)
    if _marker_doubtful(text, position, end):
        return _unsure(_clean(content))
    original = content
    content = _clean(content).strip()
    if kind == "tag":
        content = re.sub(r"^#{2,}\s*", "", content)
    marked = _Extracted(content, _parse_pure(content), True)
    marked.source = original
    tail = _clean(text[end:])
    later = _from_answer_phrase(tail)
    if later is not None:
        return later
    cue = _CORRECTION.search(tail)
    if cue is not None:
        numbers = re.findall(_TOKEN, tail[cue.end():])
        if numbers:
            last = _parse_token(numbers[-1].strip())
            if last is None or marked.value is None or last != marked.value:
                return _unsure(content)
    return marked


def _extract_reference(text: str) -> tuple[_Extracted | None, bool]:
    cleaned = _clean(text).strip()
    value = _parse_pure(cleaned)
    if value is not None:
        return _Extracted(cleaned, value), False
    if re.search(r"\\(?:begin|sqrt|pi|infty|cup|le|ge|in)\b", text) and _last_boxed(text) is None:
        return None, True
    if "\\" in text and not re.search(r"\d", cleaned):
        return None, True
    marked = _last_boxed(text) is not None or _ANSWER_TAG.search(cleaned) or _HASHES.search(cleaned)
    if not marked and _SYMBOLIC.search(cleaned):
        return None, True
    found = _extract(text)
    if found is not None and found.value is not None:
        return found, False
    if found is not None and found.non_numeric:
        return found, True
    return None, False


class MathVerifier(BaseVerifier):
    id = "math_verifier"
    version = PACKAGE_VERSION
    threshold = 1.0

    def __init__(
        self,
        rel_tol: float = 1e-6,
        abs_tol: float = 0.0,
        partial_credit: bool = False,
        symbolic: bool = False,
        reference_from_prompt: bool = False,
    ) -> None:
        if rel_tol < 0 or abs_tol < 0:
            raise ValueError("tolerances must not be negative")
        self.partial_credit = partial_credit
        self.symbolic = symbolic
        self.reference_from_prompt = reference_from_prompt
        self.rel_tol = Fraction(str(rel_tol))
        self.abs_tol = Fraction(str(abs_tol))

    @property
    def uses_expected(self) -> bool:
        return not self.reference_from_prompt

    def _equal(self, expected: Fraction, got: Fraction) -> bool:
        if expected == got:
            return True
        if expected.denominator == 1 and got.denominator == 1:
            return False
        allowed = max(self.rel_tol * max(abs(expected), abs(got)), self.abs_tol)
        return abs(expected - got) <= allowed

    def _verify_symbolic(self, completion: str, expected, found: _Extracted | None) -> VerifyResult:
        try:
            from math_verify import parse, verify
        except ImportError as exc:
            raise ImportError(
                "symbolic=True needs the optional extra: pip install 'verifyEX[math]'"
            ) from exc
        text = str(expected).strip()
        if found is not None and found.unsure:
            return VerifyResult(
                score=0.0,
                passed=False,
                diagnosis=Diagnosis(
                    summary="final answer is hedged, retracted or ambiguous",
                    expected=text[:80],
                    got=(found.raw or "")[:80],
                    mismatch_type="ambiguous_answer",
                    evidence=["symbolic mode keeps the hedge and correction guards of the numeric path"],
                    confidence=0.9,
                ),
            )
        if found is None or not (found.source or found.raw):
            return VerifyResult(
                score=0.0,
                passed=False,
                diagnosis=Diagnosis(
                    summary="no marked final answer",
                    expected=text[:80],
                    mismatch_type="no_answer",
                    evidence=["put the final answer in \\boxed{}, <answer> tags or after ####"],
                    confidence=0.9,
                ),
            )
        parse_kw: dict = {}
        verify_kw: dict = {}
        if os.name != "posix":
            parse_kw = {"parsing_timeout": None}
            verify_kw = {"timeout_seconds": None}
        try:
            gold = parse(text if "$" in text else f"${text}$", **parse_kw)
            answer = parse(f"\\boxed{{{found.source or found.raw}}}", **parse_kw)
            matched = verify(gold, answer, **verify_kw)
        except TypeError:
            gold = parse(text if "$" in text else f"${text}$")
            answer = parse(f"\\boxed{{{found.source or found.raw}}}")
            matched = verify(gold, answer)
        if matched:
            return VerifyResult.ok(score=1.0, reason="symbolically equivalent")
        return VerifyResult.fail(
            reason="symbolic mismatch",
            expected=text,
            got=str(answer[-1]) if answer else None,
            mismatch_type="wrong_answer",
        )

    def verify(self, prompt: str, completion: str, expected=None) -> VerifyResult:
        if expected is not None:
            reference, unsupported = _extract_reference(str(expected))
        elif self.reference_from_prompt:
            reference, unsupported = _extract(prompt), False
        else:
            return VerifyResult(
                score=0.0,
                passed=False,
                diagnosis=Diagnosis(
                    summary="no reference answer was given",
                    mismatch_type="no_reference",
                    evidence=[
                        "pass expected=..., or create MathVerifier(reference_from_prompt=True) "
                        "if the prompt itself ends with the reference answer"
                    ],
                    confidence=1.0,
                ),
            )
        if self.symbolic and expected is not None:
            found_any = _extract(completion)
            numeric_ref = reference is not None and reference.value is not None and not unsupported
            numeric_got = found_any is not None and found_any.value is not None
            if (found_any is not None and found_any.unsure) or not (numeric_ref and numeric_got):
                return self._verify_symbolic(completion, expected, found_any)
        if unsupported:
            return VerifyResult(
                score=0.0,
                passed=False,
                diagnosis=Diagnosis(
                    summary="reference answer is not a plain number; MathVerifier only checks numbers",
                    expected=str(expected)[:80],
                    mismatch_type="unsupported_reference",
                    evidence=["use MathVerifier(symbolic=True) with verifyEX[math] for expressions"],
                    confidence=0.9,
                ),
            )
        found = _extract(completion)

        if reference is None or reference.value is None:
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
        expected_raw = reference.raw

        if found is None:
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
        if found.value is None:
            return VerifyResult(
                score=0.0,
                passed=False,
                diagnosis=Diagnosis(
                    summary="final answer is not a plain number",
                    expected=expected_raw,
                    got=(found.raw or "")[:80],
                    mismatch_type="no_answer",
                    evidence=["the marked final answer could not be read as a number"],
                    confidence=0.9,
                ),
            )

        expected_value, got = reference.value, found.value
        got_raw = found.raw

        if self._equal(expected_value, got):
            return VerifyResult.ok(score=1.0, reason=f"correct: {got_raw}")

        rel_error = float(abs(expected_value - got) / (abs(expected_value) + Fraction(1, 10**9)))
        partial = min(max(0.0, 1.0 - rel_error), MAX_PARTIAL_SCORE) if self.partial_credit else 0.0
        mtype = "off_by_one" if abs(expected_value - got) == 1 else "wrong_value"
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
