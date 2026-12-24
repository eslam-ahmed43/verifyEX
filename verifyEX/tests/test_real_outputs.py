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
    r = MathVerifier(reference_from_prompt=True)("q", completion, expected=expected)
    assert r.passed, (r.diagnosis.mismatch_type, r.diagnosis.got)


@pytest.mark.parametrize("expected,completion", WRONG)
def test_latex_wrapped_wrong_answers_fail(expected, completion):
    assert not MathVerifier(reference_from_prompt=True)("q", completion, expected=expected).passed


def test_malformed_thousands_separator_not_accepted():
    assert not MathVerifier(reference_from_prompt=True)("q", "the final answer is $1,0834$.", expected="10834").passed


def test_latex_thousands_join():
    assert MathVerifier(reference_from_prompt=True)("q", "\\(1\\,234\\)", expected="1234").passed


ARRAY_FINAL = (
    "5. **Add the digits in the thousands place, including the carry-over:**\n   \\[\n   1 + 5 + 1 = 7\n   \\]\n   Write down 7.\n\n"
    "Putting it all together, we get:\n\\[\n\\begin{array}{r}\n1166 \\\\\n+5892 \\\\\n\\hline\n7058 \\\\\n\\end{array"
)

SECOND_ROUND_CORRECT = [
    ("7058", ARRAY_FINAL),
    ("10834", "6. **Combine all the digits**:\n   \\[\n   \\begin{array}{r}\n   9585 \\\\\n  +1249 \\\\\n   \\hline\n   10834 \\\\\n   \\end{array}\n   \\]\n\nTherefore, the final answer is:\n\\[\n\\"),
    ("6846", "5. Add thousands:\n   \\[\n   0 + 0 = 0\n   \\]\n   Write down 0.\n\n\\[\n\\begin{array}{r}\n  3041 \\\\\n  +3805 \\\\\n  \\hline\n  6846 \\\\\n\\end{array}\n\\]\n\nThus, the final answer is"),
    ("1490", "$$\n\\begin{array}{r}\n298 \\\\ \\underline{200} \\\\\n198\n\\end{array}\n$$\n\nSo the final answer is $298 \\times 5 = 1490$."),
    ("2961", "Sure, I will solve the problem step by step:\n\n1) First, we need to multiply:\n   987 * 3 = 2961\n\nSo, the final answer is:\n2) 2961"),
    ("4482", "To solve the problem 498 * 9, you simply need to calculate 498 multiplied by 9. The final answer is:\n\n\\[ 498 \\times 9 = 4482 \\]"),
    ("2064", "1. First, multiply 344 by 6:\n   \\[\n   344 \\times 6 = 2064\n   \\]\n\nSo, the answer is:\n\\[\n344 \\times 6 = 2064\n\\]"),
    ("4334", "3. Move to the tens place:\n   - The tens place is 5 + 8 = 13.\n5. Finally, add it to the hundreds place:\n   - The hundreds place is 3 + 9 = 12.\n\nTherefore, the sum of 1351 and 2983 is 4334."),
    ("2844", "\\[ = 2700 + 144 \\]\n\\[ = 2844 \\]\n\nTherefore, the final answer is:\n\n\\[ 316 \\times 9 = 2844 \\]"),
]

SECOND_ROUND_WRONG = [
    ("4608", "\\[\n64 \\times 72 = 4608\n\\]\n\n\\[\n4608 \\times 81 = 372904\n\\]\n\nSo, the final answer is:\n\n\\[\n4608 \\times 72 = 372904\n\\]"),
    ("2923", "        - **Step 4**: Add the results: \\( 2370 + 553 = 2923 \\)\n        - **Step 5**: Combine the results to get \\( 2843 \\)\n\n### Conclusion:\n\\[\n\\boxed{2843"),
]


@pytest.mark.parametrize("expected,completion", SECOND_ROUND_CORRECT)
def test_second_round_correct_answers_pass(expected, completion):
    r = MathVerifier(reference_from_prompt=True)("q", completion, expected=expected)
    assert r.passed, (r.diagnosis.mismatch_type, r.diagnosis.got)


@pytest.mark.parametrize("expected,completion", SECOND_ROUND_WRONG)
def test_second_round_wrong_answers_fail(expected, completion):
    assert not MathVerifier(reference_from_prompt=True)("q", completion, expected=expected).passed


def test_answer_is_does_not_take_first_operand():
    v = MathVerifier(reference_from_prompt=True)
    assert not v("q", "The final answer is 6 * 7 = 43", expected="6").passed
    assert v("q", "The final answer is 6 * 7 = 42", expected="42").passed
    assert v("q", "The answer is 42 - done.", expected="42").passed
