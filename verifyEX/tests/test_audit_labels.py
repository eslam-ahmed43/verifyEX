import pytest

from verifyEX import AuditEngine, BaseVerifier, MathVerifier, VerifyResult
from verifyEX.audit import equivalent_math_completions, math_cases, wrong_math_answers


class AlwaysYes(BaseVerifier):
    id = "always_yes"
    threshold = 1.0

    def verify(self, prompt, completion):
        return VerifyResult.ok(1.0, "yes")


class AlwaysNo(BaseVerifier):
    id = "always_no"
    threshold = 1.0

    def verify(self, prompt, completion):
        return VerifyResult.fail("no")


CASES = [
    ("p", "good", True),
    ("p", "good too", True),
    ("p", "bad", False),
    ("p", "bad too", False),
]


def test_lenient_verifier_has_false_positives():
    r = AuditEngine().run(AlwaysYes(), CASES)
    assert r.false_positives == 2
    assert r.false_negatives == 0
    assert r.false_positive_rate == pytest.approx(1.0)
    assert r.false_negative_rate == pytest.approx(0.0)
    assert r.accuracy == pytest.approx(0.5)
    assert r.reliability_score == pytest.approx(0.5)


def test_strict_verifier_has_false_negatives():
    r = AuditEngine().run(AlwaysNo(), CASES)
    assert r.false_negatives == 2
    assert r.false_positives == 0
    assert r.accuracy == pytest.approx(0.5)


def test_findings_point_at_the_misjudged_cases():
    r = AuditEngine().run(AlwaysYes(), CASES)
    assert [f.index for f in r.findings] == [2, 3]
    assert all(not f.should_pass and f.result.passed for f in r.findings)


def test_two_element_cases_default_to_should_pass():
    r = AuditEngine().run(AlwaysNo(), [("p", "c")])
    assert r.should_pass_count == 1
    assert r.false_negatives == 1


def test_dict_cases():
    r = AuditEngine().run(AlwaysYes(), [{"prompt": "p", "completion": "c", "should_pass": False}])
    assert r.false_positives == 1


def test_rates_are_none_without_the_matching_labels():
    r = AuditEngine().run(AlwaysYes(), [("p", "c", True)])
    assert r.false_positive_rate is None
    assert r.false_negative_rate == 0.0


def test_summary_mentions_labels_and_findings():
    s = AuditEngine().run(AlwaysYes(), CASES).summary()
    assert "False positives" in s
    assert "Misjudged cases (2)" in s


def test_summary_truncates_long_finding_lists():
    cases = [("p", f"bad {i}", False) for i in range(9)]
    s = AuditEngine().run(AlwaysYes(), cases).summary()
    assert "and 4 more" in s


def test_bad_case_shape_rejected():
    with pytest.raises(ValueError):
        AuditEngine().run(AlwaysYes(), [("only", "two", True, "extra", "more")])


def test_empty_case_list():
    r = AuditEngine().run(AlwaysYes(), [])
    assert r.total == 0
    assert r.accuracy == 0.0


def test_equivalent_completions_never_include_the_wrong_value():
    for answer in ["42", "3.5", "-7", "0", "1000"]:
        assert answer in equivalent_math_completions(answer)[0]


def test_wrong_answers_differ_from_the_truth():
    for answer in ["42", "3.5", "-7", "0", "1000"]:
        wrong = wrong_math_answers(answer)
        assert wrong
        assert answer not in wrong


def test_math_cases_are_labeled_both_ways():
    cases = math_cases(["42"])
    assert any(c[2] for c in cases)
    assert any(not c[2] for c in cases)
    assert all(c[0] == "Compute the value." and c[3] == "42" for c in cases)


def test_math_cases_reject_non_numbers():
    with pytest.raises(ValueError):
        math_cases(["forty-two"])


def test_math_verifier_is_accurate_on_generated_cases():
    answers = ["42", "3.5", "-7", "0", "1000", "12345", "100000", "2.25", "999999"]
    r = AuditEngine().run(MathVerifier(reference_from_prompt=True), math_cases(answers))
    assert r.false_negatives == 0
    assert r.false_positives == 0
    assert r.reliability_score == 1.0


def test_loose_tolerance_is_caught_by_the_audit():
    r = AuditEngine().run(MathVerifier(rel_tol=0.05), math_cases(["3.5", "12.5"]))
    assert r.false_positives > 0
