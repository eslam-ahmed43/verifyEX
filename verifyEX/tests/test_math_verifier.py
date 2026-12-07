import pytest
from verifyEX.verifiers import MathVerifier


@pytest.fixture
def v():
    return MathVerifier()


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


def test_tolerance(v):
    r = v("#### 100", "99.999")
    assert r.passed
