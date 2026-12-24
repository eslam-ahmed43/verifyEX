import pytest
from verifyEX.verifiers import MathVerifier
from verifyEX.audit import AuditEngine


MATH_CASES = [
    ("What is 2+2? #### 4", "The answer is 4"),
    ("What is 3*3? #### 9", "It is 9"),
    ("What is 10-7? #### 3", "I think 5"),
    ("What is 100/4? #### 25", "25"),
    ("What is 6+6? #### 12", "no idea"),
]


def test_audit_basic():
    engine = AuditEngine()
    report = engine.run(MathVerifier(reference_from_prompt=True), MATH_CASES)
    assert report.total == 5
    assert report.passed == 3
    assert report.failed == 2
    assert 0.0 <= report.reliability_score <= 1.0
    assert "wrong_answer" in report.mismatch_distribution or "no_answer" in report.mismatch_distribution


def test_audit_summary_string():
    engine = AuditEngine()
    report = engine.run(MathVerifier(reference_from_prompt=True), MATH_CASES)
    s = report.summary()
    assert "Verifier" in s
    assert "Reliability" in s


def test_audit_all_pass():
    engine = AuditEngine()
    cases = [
        ("#### 1", "1"),
        ("#### 2", "2"),
        ("#### 3", "3"),
    ]
    report = engine.run(MathVerifier(reference_from_prompt=True), cases)
    assert report.passed == 3
    assert report.reliability_score == 1.0
