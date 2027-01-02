import pytest

pytest.importorskip("math_verify")

from verifyEX import MathVerifier  # noqa: E402

V = MathVerifier(symbolic=True)


@pytest.mark.parametrize(
    "completion,expected",
    [
        ("\\boxed{2\\sqrt{2}}", "\\sqrt{8}"),
        ("\\boxed{x^2+2x+1}", "(x+1)^2"),
        ("\\boxed{[1, 3)}", "[1,3)"),
        ("The final answer is $\\boxed{\\frac{1}{2}\\sqrt{3}}$.", "\\frac{\\sqrt{3}}{2}"),
        ("\\boxed{x^2+1} wait, actually I made a mistake. The answer is \\boxed{(x+1)^2}", "x^2+2x+1"),
        ("\\boxed{0.75}", "\\frac{3}{4}"),
    ],
)
def test_equivalent_symbolic_answers_pass(completion, expected):
    assert V("", completion, expected=expected).passed


@pytest.mark.parametrize(
    "completion,expected",
    [
        ("\\boxed{(x-1)^2}", "(x+1)^2"),
        ("\\boxed{(1,3)}", "[1,3)"),
        ("\\boxed{(x+1)^2} wait, I made a mistake, the answer is \\boxed{x^2+1}", "(x+1)^2"),
        ("I am not sure, but maybe the answer is \\boxed{\\sqrt{8}}", "\\sqrt{8}"),
        ("The answer is not \\boxed{\\frac{1}{2}}.", "\\frac{1}{2}"),
        ("It could be \\boxed{\\pi^2} or \\boxed{\\pi}", "\\pi"),
        ("I could not solve this.", "\\sqrt{8}"),
    ],
)
def test_wrong_or_doubtful_symbolic_answers_fail(completion, expected):
    assert not V("", completion, expected=expected).passed


def test_numeric_answers_still_use_the_exact_path():
    assert V("", "\\boxed{42}", expected="42").passed
    assert not V("", "\\boxed{41}", expected="42").passed
