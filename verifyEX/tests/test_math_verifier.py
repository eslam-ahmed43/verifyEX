import pytest
from verifyEX.verifiers import MathVerifier


@pytest.fixture
def v():
    return MathVerifier(reference_from_prompt=True)


def test_exact_match(v):
    r = v("What is 2+2? #### 4", "The answer is 4")
    assert r.passed and r.score == 1.0


def test_wrong_answer(v):
    r = v("What is 2+2? #### 4", "The answer is 5")
    assert not r.passed
    assert r.diagnosis.expected == "4"
    assert r.diagnosis.got == "5"


def test_off_by_one(v):
    r = v("What is 10+10? #### 20", "I think it is 21")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "off_by_one"


def test_no_answer_in_completion(v):
    r = v("What is 5*5? #### 25", "I have no idea")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "no_answer"


def test_no_expected_in_prompt(v):
    r = v("What is the capital of France?", "Paris")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "parse_error"


def test_float_match(v):
    r = v("What is 1/4? #### 0.25", "The answer is 0.25")
    assert r.passed


def test_strict_by_default(v):
    assert not v("#### 100", "99.999").passed


def test_tolerance_is_opt_in():
    loose = MathVerifier(reference_from_prompt=True, rel_tol=1e-3)
    assert loose("#### 100", "99.999").passed
    assert not loose("#### 100", "99").passed


def test_abs_tolerance():
    assert MathVerifier(reference_from_prompt=True, abs_tol=0.01)("#### 5", "5.005").passed


def test_negative_tolerance_rejected():
    with pytest.raises(ValueError):
        MathVerifier(reference_from_prompt=True, rel_tol=-1)


@pytest.mark.parametrize("completion", [
    "42.", "So the result is 42.", "**42**", "\\boxed{42}", "$42$",
    "The answer is 42!", "= 42", "42.0", "  42  ", "Answer: 42",
])
def test_equivalent_forms_are_accepted(v, completion):
    assert v("#### 42", completion).passed


@pytest.mark.parametrize("answer,wrong", [
    ("1000", "1001"), ("12345", "12346"), ("100000", "99999"), ("1000000", "1000001"),
])
def test_large_off_by_one_is_rejected(v, answer, wrong):
    r = v("#### " + answer, wrong)
    assert not r.passed
    assert r.diagnosis.mismatch_type == "off_by_one"


def test_thousands_separator(v):
    assert v("#### 1000", "The answer is 1,000.").passed
    assert v("#### 1234567", "1,234,567").passed


def test_comma_separated_list_is_not_merged(v):
    assert not v("#### 42", "4, 2").passed


def test_decimal_equivalence(v):
    assert v("#### 3.5", "3.50").passed
    assert v("#### 3.50", "3.5").passed


def test_wrong_answers_score_zero_by_default(v):
    assert v("#### 100000", "100001").score == 0.0
    assert v("#### 4", "5").score == 0.0


def test_partial_credit_is_opt_in_and_capped():
    pc = MathVerifier(reference_from_prompt=True, partial_credit=True)
    near = pc("#### 100000", "100001")
    far = pc("#### 100", "150")
    assert not near.passed
    assert near.score <= 0.99
    assert 0.0 < far.score < near.score
    assert pc("#### 100", "100").score == 1.0


def test_answer_tags():
    v = MathVerifier(reference_from_prompt=True)
    assert v("q", "<think>6*7</think><answer>42</answer>", expected="42").passed
    assert v("q", "<answer> 42. </answer>", expected="42").passed
    assert v("q", "<answer>$1,000$</answer>", expected="1000").passed
    assert not v("q", "<answer>41</answer>", expected="42").passed
    assert not v("q", "<answer>420</answer>", expected="42").passed
