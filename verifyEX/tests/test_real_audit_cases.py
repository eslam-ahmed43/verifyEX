import pytest

from verifyEX import MathVerifier

PASS_CASES = [
    ("60", r"= 60\% \] Thus, the percentage is \(\boxed{60\%}\)."),
    ("10", r"Therefore, the factory makes \( \boxed{10\%} \) more per day."),
    ("18000", r"So, Jessica pays a total of $\boxed{\$18,000}$  in a year."),
    ("255", r"So, Shiela will pay $\boxed{\$255}$  each month."),
    ("32", r"Therefore, Ali has $\boxed{\$32}$  left after buying dinner."),
    ("1", r"Thus, Kelly paid \(\boxed{1 \text{ dollar}}\) more than Becky."),
    ("623", "Combined weight = 125 + 498\nCombined weight = 623 pounds\n\nTherefore, the combined weight is 623 pounds."),
    ("270", r"\[ 250 \text{ marbles} + 20 \text{ marbles} = 270 \text{ marbles} \]" + "\n\nSo, Maddison has 270 marbles."),
    ("175", "Total weight = 7 sacks × 25 kg/sack = 175 kg\n\nSo, Goldy gave 175 kilograms."),
    ("15", r"\frac{900 \text{ minutes}}{60 \text{ minutes/hour}} = 15 \text{ hours}" + "\n\nTherefore, it would take 15 hours."),
    ("70", r"0.70 \times 100\% = 70\%" + "\n\nThus, the pass rate is \\(\\boxed{70\\%}\\)."),
    ("105", r"\text{Total} = 35 + 70 = 105 \text{ questions}" + "\n\nThus, the total is 105 questions."),
    ("1920", "Total Cost = $1920\n\nTherefore, Bob will need to spend $1920 on potting soil."),
    ("0.5", r"\boxed{\frac12}"),
    (r"\frac43", r"the value is \boxed{\frac{4}{3}}"),
    ("145", r"Thus, \(\alpha\) is \boxed{145^\circ}"),
]

FAIL_CASES = [
    (r"\frac{16}{27}", r"Thus, the amount left is \(\boxed{\frac{2}{27}}\)"),
    (r"\frac{\sqrt{21}}{5}", r"\(\sin T\) is \(\boxed{\frac{2}{5}}\)"),
    ("(6,31,-1)", r"the ordered triple is \(\boxed{(-3, 4, -1)}\)"),
    (r"16 \sqrt{3}", r"the side length is \(\boxed{4\sqrt{3}}\)"),
    (r"1+2\sqrt{3}", r"the surface area is \(\boxed{\sqrt{3}}\)"),
    ("x^3+3x-6", r"the result is \(\boxed{x^3 + 3x - 6}\)"),
    ("12", r"the number of bales is \(\boxed{B + 12}\)"),
    ("2", r"the latest start time is \(\boxed{2:34 \text{ PM}}\)"),
    ("5x - 7y + 11z + 4 = 0", r"the plane is \(\boxed{64x + 64y + 64z = 0}\)"),
    ("60", r"= 12 and the percentage is \(\boxed{20\%}\)"),
]


@pytest.mark.parametrize("expected,completion", PASS_CASES)
def test_real_correct_answers_pass(expected, completion):
    result = MathVerifier(reference_from_prompt=True)("q", completion, expected=expected)
    assert result.passed, (result.diagnosis.mismatch_type, result.diagnosis.got)


@pytest.mark.parametrize("expected,completion", FAIL_CASES)
def test_real_wrong_answers_fail(expected, completion):
    assert not MathVerifier(reference_from_prompt=True)("q", completion, expected=expected).passed


def test_symbolic_reference_is_reported_not_guessed():
    result = MathVerifier(reference_from_prompt=True)("q", r"\boxed{4\sqrt{3}}", expected=r"16 \sqrt{3}")
    assert result.diagnosis.mismatch_type == "unsupported_reference"


def test_symbolic_backend_when_installed():
    pytest.importorskip("math_verify")
    verifier = MathVerifier(reference_from_prompt=True, symbolic=True)
    assert verifier("q", r"\boxed{(b+2)(a+5)}", expected="(a+5)(b+2)").passed
    assert verifier("q", r"\boxed{6 + 9i}", expected="6+9i").passed
    assert not verifier("q", r"\boxed{4\sqrt{3}}", expected=r"16 \sqrt{3}").passed


SECOND_ROUND_PASS = [
    ("7", "so 84 eggs / 12 eggs/dozen = 7 dozens of eggs.\n\nFinal Answer: Claire will eat 7 dozens of eggs in 4 weeks."),
    ("50", "Total distance = 30 + 20 = 50 miles.\n\nFinal Answer: Rosie can run 50 miles in 7 hours."),
    ("92", "So, she will need 72 + 20 = 92 books to complete her task.\n\nTherefore, Wendy will need to carry 92 books to complete her task."),
    ("215", "3.5833 hours * 60 minutes/hour = 214.998 minutes\n\nFinal Answer: Max will take approximately 215 minutes to watch the two movies."),
    ("80", r"So, the original length of the dress was $\boxed{80cm}$ ."),
    ("2", "Final Answer: It will take John 2 weeks to save $80."),
]


@pytest.mark.parametrize("expected,completion", SECOND_ROUND_PASS)
def test_second_round_real_answers_pass(expected, completion):
    result = MathVerifier(reference_from_prompt=True)("q", completion, expected=expected)
    assert result.passed, (result.diagnosis.mismatch_type, result.diagnosis.got)


def test_final_answer_expression_is_not_first_operand():
    assert not MathVerifier(reference_from_prompt=True)("q", "The final answer is 6 * 7 = 43", expected="6").passed


def test_text_reference_is_routed_to_symbolic_not_parse_error():
    result = MathVerifier(reference_from_prompt=True)("q", r"\boxed{Evelyn}", expected=r"\text{Evelyn}")
    assert result.diagnosis.mismatch_type == "unsupported_reference"


def test_symbolic_text_and_choice_answers():
    pytest.importorskip("math_verify")
    verifier = MathVerifier(reference_from_prompt=True, symbolic=True)
    assert verifier("q", r"the answer is \boxed{east}", expected=r"\text{east}").passed
    assert verifier("q", r"\boxed{\text{C}}", expected=r"\text{(C)}").passed


THIRD_ROUND_PASS = [
    ("595", "In total, there were 175 diamonds + 140 rubies + 280 emeralds = 595 gems in the chest."),
    ("4000", "Therefore, John can harvest 1000 pineapples * 4 periods = 4000 pineapples in a year."),
    ("100", "so her farm produces 10 acres * 10 barrels/acre = 100 barrels of wine per year."),
    ("4", "So, it will take Adam 0.335 * 12 months = 4 months to be tall enough to ride."),
]
THIRD_ROUND_FAIL = [
    ("0", r"\[ 2(4) - 7 = 8 - 7 = 1 \neq 0, \] and so on \[ 13 \neq 0 \]"),
    ("2", "we get the condition\n\\[ a > 2 \\]"),
    ("5", "so the value satisfies x < 5"),
]


@pytest.mark.parametrize("expected,completion", THIRD_ROUND_PASS)
def test_third_round_real_answers_pass(expected, completion):
    assert MathVerifier(reference_from_prompt=True)("q", completion, expected=expected).passed


@pytest.mark.parametrize("expected,completion", THIRD_ROUND_FAIL)
def test_relations_are_not_answers(expected, completion):
    assert not MathVerifier(reference_from_prompt=True)("q", completion, expected=expected).passed
