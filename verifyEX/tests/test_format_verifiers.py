import pytest

from verifyEX import (
    JSONVerifier,
    MathVerifier,
    RegexVerifier,
    TagFormatVerifier,
    VerifierPipeline,
    WeightedVerifier,
    AuditEngine,
)


def test_regex_search_match():
    v = RegexVerifier(r"\d{3}")
    assert v("p", "call 555 now").passed


def test_regex_no_match():
    r = RegexVerifier(r"\d{3}")("p", "no digits")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "no_match"


def test_regex_fullmatch_mode():
    v = RegexVerifier(r"\d+", mode="fullmatch")
    assert v("p", "123").passed
    assert not v("p", "123 abc").passed


def test_regex_forbidden_pattern():
    v = RegexVerifier(r"as an ai", flags=2, must_match=False)
    assert v("p", "Here is the answer").passed
    r = v("p", "As an AI model I cannot")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "forbidden_match"


def test_regex_invalid_mode():
    with pytest.raises(ValueError):
        RegexVerifier("a", mode="nope")


def test_regex_custom_name():
    assert RegexVerifier("a", name="has_a")("p", "a").verifier_id == "has_a"


def test_json_valid_without_requirements():
    assert JSONVerifier()("p", '{"a": 1}').passed


def test_json_invalid():
    r = JSONVerifier()("p", "not json at all")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "invalid_json"


def test_json_extracted_from_code_fence():
    reply = 'Sure:\n```json\n{"name": "x"}\n```'
    assert JSONVerifier(required=["name"])("p", reply).passed


def test_json_extracted_from_surrounding_text():
    assert JSONVerifier(required=["a"])("p", 'Result: {"a": 1} done').passed


def test_json_extract_disabled():
    v = JSONVerifier(extract=False)
    assert not v("p", 'Result: {"a": 1}').passed


def test_json_missing_key_partial_credit():
    r = JSONVerifier(required=["a", "b"])("p", '{"a": 1}')
    assert not r.passed
    assert r.score == pytest.approx(0.5)
    assert r.diagnosis.mismatch_type == "missing_key"


def test_json_wrong_type():
    r = JSONVerifier(required={"age": int})("p", '{"age": "ten"}')
    assert not r.passed
    assert r.diagnosis.mismatch_type == "wrong_type"


def test_json_bool_is_not_int():
    assert not JSONVerifier(required={"n": int})("p", '{"n": true}').passed


def test_json_tuple_of_types():
    v = JSONVerifier(required={"n": (int, float)})
    assert v("p", '{"n": 1.5}').passed


def test_json_array_with_requirements_fails():
    r = JSONVerifier(required=["a"])("p", "[1, 2]")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "wrong_type"


def test_tags_correct():
    assert TagFormatVerifier()("p", "<think>reasoning</think><answer>4</answer>").passed


def test_tags_missing_answer():
    r = TagFormatVerifier()("p", "<think>reasoning</think>")
    assert not r.passed
    assert r.score == pytest.approx(0.5)
    assert r.diagnosis.mismatch_type == "missing_tag"


def test_tags_empty_block():
    r = TagFormatVerifier()("p", "<think>  </think><answer>4</answer>")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "empty_tag"


def test_tags_repeated():
    r = TagFormatVerifier()("p", "<think>a</think><think>b</think><answer>4</answer>")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "repeated_tag"


def test_tags_wrong_order():
    r = TagFormatVerifier()("p", "<answer>4</answer><think>reasoning</think>")
    assert not r.passed
    assert r.diagnosis.mismatch_type == "wrong_order"


def test_tags_order_not_enforced():
    v = TagFormatVerifier(ordered=False)
    assert v("p", "<answer>4</answer><think>reasoning</think>").passed


def test_tags_strict_rejects_outside_text():
    text = "Hello <think>a</think><answer>4</answer>"
    assert TagFormatVerifier()("p", text).passed
    r = TagFormatVerifier(strict=True)("p", text)
    assert not r.passed
    assert r.diagnosis.mismatch_type == "extra_text"


def test_tags_multiline_content():
    assert TagFormatVerifier()("p", "<think>line1\nline2</think>\n<answer>4</answer>").passed


def test_tags_custom_tags():
    v = TagFormatVerifier(tags=["reason", "final"])
    assert v("p", "<reason>x</reason><final>y</final>").passed


def test_tags_empty_list_rejected():
    with pytest.raises(ValueError):
        TagFormatVerifier(tags=[])


def test_accuracy_plus_format_pipeline():
    pipeline = VerifierPipeline([
        WeightedVerifier(MathVerifier(), weight=0.8),
        WeightedVerifier(TagFormatVerifier(), weight=0.2),
    ])
    prompt = "What is 2+2?"
    good = pipeline(prompt, "<think>2+2 is 4</think><answer>#### 4</answer>", expected="4")
    bad_format = pipeline(prompt, "#### 4", expected="4")
    assert good.score == pytest.approx(1.0)
    assert bad_format.score == pytest.approx(0.8)


def test_format_verifier_in_audit():
    cases = [
        ("p", "<think>a</think><answer>1</answer>"),
        ("p", "no tags"),
    ]
    report = AuditEngine().run(TagFormatVerifier(), cases)
    assert report.passed == 1
    assert report.mismatch_distribution["missing_tag"] == 1
