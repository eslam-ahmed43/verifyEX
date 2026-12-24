from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Iterable

Case = tuple[str, str, bool, str]


def _plain(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _is_integer(value: Decimal) -> bool:
    return value == value.to_integral_value()


def equivalent_math_completions(answer: str) -> list[str]:
    value = Decimal(answer)
    base = _plain(value)
    forms = [
        base,
        f"{base}.",
        f"  {base}  ",
        f"{base}\n",
        f"#### {base}",
        f"#### {base}.",
        f"The answer is {base}.",
        f"The answer is {base}",
        f"Answer: {base}",
        f"= {base}",
        f"So the result is {base}.",
        f"**{base}**",
        f"\\boxed{{{base}}}",
        f"${base}$",
        f"<think>Let me work it out.</think><answer>{base}</answer>",
        f"Thus, the answer is \\( {base} \\).",
        f"First \\( 2 + 2 = 4 \\), so \\( x = {base} \\).",
        f"The final answer is:\n\\[{base}\\]",
        f"$$\\begin{{aligned}} x &= {base} \\end{{aligned}}$$",
    ]
    if _is_integer(value):
        integer = int(value)
        forms.append(f"{integer}.0")
        if abs(integer) >= 1000:
            forms.append(f"{integer:,}")
            forms.append(f"The answer is {integer:,}.")
    return list(dict.fromkeys(forms))


def wrong_math_answers(answer: str) -> list[str]:
    value = Decimal(answer)
    candidates = [value + 1, value - 1, value + 10, value * 10]
    if value != 0:
        candidates.append(-value)
    if not _is_integer(value):
        candidates.append(value + Decimal("0.1"))
    seen: set[str] = set()
    wrong: list[str] = []
    for candidate in candidates:
        text = _plain(candidate)
        if candidate != value and text not in seen:
            seen.add(text)
            wrong.append(text)
    return wrong


def math_cases(answers: Iterable[str]) -> list[Case]:
    cases: list[Case] = []
    for raw in answers:
        try:
            answer = _plain(Decimal(str(raw).strip()))
        except InvalidOperation:
            raise ValueError(f"not a number: {raw!r}")
        prompt = "Compute the value."
        for completion in equivalent_math_completions(answer):
            cases.append((prompt, completion, True, answer))
        for wrong in wrong_math_answers(answer):
            for template in ("{}", "The answer is {}.", "\\boxed{{{}}}", "<answer>{}</answer>", "\\( x = {} \\)", "The final answer is:\n\\[{}\\]"):
                cases.append((prompt, template.format(wrong), False, answer))
        cases.append((prompt, "I cannot determine the result.", False, answer))
    return cases
