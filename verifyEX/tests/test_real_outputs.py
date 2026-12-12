import pytest

from verifyEX import MathVerifier

CORRECT = [
    ("7058", "Now, \\(1 + 5 + 1 = 7\\). Write 7 in the thousands place.\n\nTherefore, \\(1166 + 5892 = 7058\\) in expanded form by step-by-step addition."),
    ("1490", "   \\[ 298 * 5 = 1490 \\]\n\nThus, the answer is \\( 1490 \\)."),
    ("1196", "1. Multiply the numbers: \\(13 \\times 92 = 1196\\).\n\nSo, \\(13 \\times 92 = 1196\\)."),
    ("14231", "Step 1: Add the two numbers directly.\n\\(6337 + 7894 = 14231\\)\n\nSo, \\(6337 + 7894 = 14231\\)."),
    ("6580", "4. Simplify the expression: \\( 6580 - 0 = 6580 \\).\n\nSo, \\( 94 \\times 70 = 6580 \\)."),
    ("1624", "\\[1120 + 504 = 1624\\]\n\nSo the final answer is:\n\\[1624\\]"),
    ("390", "$$\n\\begin{array}{|rcl|}\n\\hline\n15 * 26 & = & 15 \\times 26 \\\\\n           & = & 390 \\\\\n\\hline\n\\end{array}\n$$"),
    ("390", "$$\\begin{align*}15 \\times 26 &= 15 \\times (20+6)\\\\&= 15 \\times 20 + 15 \\times 6\\\\&= 300 + 90\\\\&= 390\\end{align*}$$"),
    ("2340", "4. Add the results: \\( 30 + 30 = 60 \\).\n\nSo, \\( 65 \\times 36 = 2340 \\)."),
    ("1685", "$$\n\\begin{aligned}\n& 337 \\times 5 \\\\\n= & 1685 \\\\\n\\end{aligned}\n$$"),
    ("1776", "To solve the problem, you simply multiply 24 by 74. This gives you:\n\n\\[ 24 \\times 74 = 1776 \\]"),
    ("3233", "Therefore, the multiplication gives you 3050 + 183 = 3233.\n\nThe final answer is 3233.\n\nSo, the step-by-step solution is:\n1. Break 53 into 50 + 3.\n2. Multiply 61 by each part.\n3. Add the results."),
]

WRONG = [
    ("1175", "1. Count from the right (0) to the end:\n   - 235 multiplied by 5 gives us 1175.\n\n2. Add the carry-over \\(5\\): \\(1175 + 5 = 1220\\).\n\nSo, \\(235 \\times 5 = 1220\\)."),
    ("42", "\\( 6 \\times 7 = 43 \\)"),
    ("42", "$$ 6 \\times 7 = 41 $$"),
    ("42", "The answer is \\( 41 \\)."),
    ("42", "so \\[ x = 4 + 2 \\]"),
]


@pytest.mark.parametrize("expected,completion", CORRECT)
def test_latex_wrapped_correct_answers_pass(expected, completion):
    r = MathVerifier()("q", completion, expected=expected)
    assert r.passed, (r.diagnosis.mismatch_type, r.diagnosis.got)


@pytest.mark.parametrize("expected,completion", WRONG)
def test_latex_wrapped_wrong_answers_fail(expected, completion):
    assert not MathVerifier()("q", completion, expected=expected).passed


def test_malformed_thousands_separator_not_accepted():
    assert not MathVerifier()("q", "the final answer is $1,0834$.", expected="10834").passed


def test_latex_thousands_join():
    assert MathVerifier()("q", "\\(1\\,234\\)", expected="1234").passed
