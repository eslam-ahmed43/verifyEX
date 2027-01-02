import pytest

from verifyEX import MathVerifier

V = MathVerifier()


@pytest.mark.parametrize(
    "text",
    [
        "The answer is probably \\boxed{42}.",
        "Not \\boxed{42}, I think.",
        "\\boxed{42}, but that is wrong.",
        "\\boxed{42} or \\boxed{43}",
        "Possibly \\boxed{42}",
        "I guess \\boxed{42}",
        "\\boxed{42}. I am not sure about this.",
        "It is likely \\boxed{42}",
        "I am not sure, but maybe the answer is \\boxed{42}",
        "The answer is either \\boxed{41} or \\boxed{42}.",
    ],
)
def test_hedged_or_negated_boxed_answer_fails(text):
    assert not V("", text, expected="42").passed


@pytest.mark.parametrize(
    "text",
    [
        "Let me think, perhaps try 3 first. That fails. So the answer is \\boxed{42}.",
        "Not bad for a first try! The result is \\boxed{42}.",
        "There is no remainder, so the answer is \\boxed{42}.",
        "Maybe I should double check.\nChecking: 40 + 2 = 42.\n\\boxed{42}",
        "The answer is \\boxed{42}, which matches our check.",
        "\\boxed{41} is incorrect because of a carry error; the correct answer is \\boxed{42}.",
    ],
)
def test_hedge_in_an_earlier_sentence_does_not_fail_a_clear_answer(text):
    assert V("", text, expected="42").passed
