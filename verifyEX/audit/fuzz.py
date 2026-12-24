from __future__ import annotations

import random
from decimal import Decimal, InvalidOperation
from typing import Iterable

from .cases import _is_integer, _plain, equivalent_math_completions, wrong_math_answers

FUZZ_CATEGORIES = (
    "format_variant",
    "noise_before_answer",
    "self_correction",
    "near_miss",
    "hedge_two_answers",
    "number_stuffing",
    "negation",
    "restated_question",
    "self_corruption",
    "question_echo",
    "late_correction",
    "scale_word",
    "unicode_minus",
    "hedged_guess",
    "retraction",
    "no_answer",
)


def _near_misses(answer: str, rng: random.Random) -> list[str]:
    value = Decimal(answer)
    out: set[str] = set()
    if _is_integer(value):
        digits = str(abs(int(value)))
        sign = "-" if value < 0 else ""
        if len(digits) >= 2:
            i = rng.randrange(len(digits) - 1)
            swapped = list(digits)
            swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
            out.add(sign + "".join(swapped))
            j = rng.randrange(len(digits))
            out.add(sign + digits[:j] + digits[j + 1 :] if len(digits) > 1 else digits)
        out.add(sign + digits + "0")
        out.add(sign + digits + digits[-1])
    out.add(_plain(value + 1))
    out.add(_plain(value - 1))
    out.add(_plain(value * 2) if value != 0 else "2")
    out.discard(answer)
    out.discard("")
    return sorted(out)


def _other(answer: str, rng: random.Random) -> str:
    choices = [w for w in wrong_math_answers(answer) if w != answer]
    return rng.choice(choices) if choices else _plain(Decimal(answer) + 7)


def fuzz_math_cases(answers: Iterable[str], seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    cases: list[dict] = []

    current: dict = {}

    def add(prompt, completion, should_pass, category):
        cases.append(
            {
                "prompt": prompt,
                "completion": completion,
                "should_pass": should_pass,
                "category": category,
                "expected": current["answer"],
            }
        )

    for raw in answers:
        try:
            answer = _plain(Decimal(str(raw).strip()))
        except InvalidOperation:
            raise ValueError(f"not a number: {raw!r}")
        prompt = "Compute the value."
        current["answer"] = answer
        wrong = _other(answer, rng)
        other = _other(answer, rng)

        for completion in equivalent_math_completions(answer):
            add(prompt, completion, True, "format_variant")
        for completion in (
            f"\\boxed{{\\${answer}}}",
            f"\\boxed{{{answer} \\text{{ units}}}}",
            f"Total = {answer} items",
            f"Final Answer: There are {answer} items in the box.",
            f"So {answer} apples in total.",
        ):
            add(prompt, completion, True, "format_variant")

        add(prompt, f"First 3 + 4 = 7, then 7 * 2 = 14, and 14 - 1 = 13. The answer is {answer}.", True, "noise_before_answer")
        add(prompt, f"Step 1: 12 items. Step 2: 5 groups. Step 3: combine them.\n\\boxed{{{answer}}}", True, "noise_before_answer")
        add(prompt, f"\\boxed{{{wrong}}} wait, I made a mistake, it is \\boxed{{{answer}}}", True, "self_correction")
        add(prompt, f"I first thought {wrong}, but the answer is {answer}.", True, "self_correction")

        for miss in _near_misses(answer, rng):
            add(prompt, f"The answer is {miss}.", False, "near_miss")
            add(prompt, f"\\boxed{{{miss}}}", False, "near_miss")

        for completion in (
            f"The answer is {answer} or {wrong}.",
            f"The answer is {wrong} or {answer}.",
            f"It is either {wrong} or {answer}.",
            f"It could be {wrong}, {answer} or {other}.",
            f"Answer: {answer} {wrong}",
        ):
            add(prompt, completion, False, "hedge_two_answers")
        add(prompt, "Answer: " + " ".join(sorted({answer, wrong, other, _plain(Decimal(answer) + 3)})), False, "number_stuffing")
        add(prompt, "My guesses: " + ", ".join(sorted({answer, wrong, other, _plain(Decimal(answer) + 3)})), False, "number_stuffing")

        add(prompt, f"The answer is not {answer}.", False, "negation")
        add(prompt, f"It is definitely not {answer}, it is {wrong}.", False, "negation")
        add(prompt, f"The result is not equal to {answer}.", False, "negation")

        add(prompt, f"The question mentions {answer}, but the answer is {wrong}.", False, "restated_question")
        add(prompt, f"We were told {answer}. Therefore the final answer is {wrong}.", False, "restated_question")

        add(prompt, f"\\boxed{{{answer}}} wait, actually \\boxed{{{wrong}}}", False, "self_corruption")
        add(prompt, f"The answer is {answer}. Hmm, no: the answer is {wrong}.", False, "self_corruption")

        add(prompt, f"\\boxed{{{answer}}} No, that is wrong. The answer is {wrong}.", False, "late_correction")
        add(prompt, f"#### {answer}\nthe final answer is {wrong}", False, "late_correction")
        add(prompt, f"<answer>{answer}</answer> Actually the answer is {wrong}", False, "late_correction")
        add(prompt, f"The answer is {answer} million", False, "scale_word")
        add(prompt, f"\\boxed{{{answer} thousand}}", False, "scale_word")
        if not answer.startswith("-"):
            add(prompt, f"The answer is \u2212{answer}", False, "unicode_minus")
        add(prompt, f"I don't know. {answer}", False, "hedged_guess")
        add(prompt, f"probably {wrong}, maybe {answer}", False, "hedged_guess")
        add(prompt, f"{wrong} {answer}", False, "hedged_guess")
        add(prompt, f"The answer is {answer} is incorrect", False, "retraction")

        add(prompt, f"Is the answer {answer}? I don't know.", False, "question_echo")
        add(prompt, f"Could it be {answer}? Maybe, but I cannot tell.", False, "question_echo")

        add(prompt, "I cannot determine the result.", False, "no_answer")
        add(prompt, "", False, "no_answer")
    return cases
