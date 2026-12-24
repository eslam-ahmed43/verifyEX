import pytest
import tempfile
from pathlib import Path

from verifyEX.registry import VerifierRegistry, RegistryEntry
from verifyEX.verifiers import MathVerifier, CodeVerifier


@pytest.fixture
def tmp_registry(tmp_path):
    return VerifierRegistry(registry_dir=tmp_path / "registry")


def test_publish_and_list(tmp_registry):
    v = MathVerifier(reference_from_prompt=True)
    entry = tmp_registry.publish(v, name="math", author="test", tags=["math"])
    assert entry.name == "math"
    assert entry.author == "test"
    assert "math" in entry.tags
    entries = tmp_registry.list_verifiers()
    assert len(entries) == 1
    assert entries[0].name == "math"


def test_list_by_tag(tmp_registry):
    tmp_registry.publish(MathVerifier(reference_from_prompt=True), name="math", tags=["math", "gsm8k"])
    tmp_registry.publish(CodeVerifier(), name="code", tags=["code"])
    math_only = tmp_registry.list_verifiers(tag="math")
    assert len(math_only) == 1
    assert math_only[0].name == "math"


def test_pull_verifier(tmp_registry):
    tmp_registry.publish(MathVerifier(reference_from_prompt=True), name="math", tags=["math"])
    v = tmp_registry.pull("math")
    assert isinstance(v, MathVerifier)
    result = v("What is 2+2? The answer is #### 4", "#### 4")
    assert result.passed


def test_pull_missing_raises(tmp_registry):
    with pytest.raises(KeyError):
        tmp_registry.pull("nonexistent")


def test_remove_verifier(tmp_registry):
    tmp_registry.publish(MathVerifier(reference_from_prompt=True), name="math", tags=["math"])
    tmp_registry.remove("math")
    assert tmp_registry.list_verifiers() == []


def test_remove_missing_raises(tmp_registry):
    with pytest.raises(KeyError):
        tmp_registry.remove("nonexistent")


def test_info(tmp_registry):
    tmp_registry.publish(MathVerifier(reference_from_prompt=True), name="math", description="GSM8K verifier")
    info = tmp_registry.info("math")
    assert info.description == "GSM8K verifier"
    assert info.verifier_class == "MathVerifier"


def test_registry_persists(tmp_path):
    reg1 = VerifierRegistry(registry_dir=tmp_path / "registry")
    reg1.publish(MathVerifier(reference_from_prompt=True), name="math", tags=["math"])
    reg2 = VerifierRegistry(registry_dir=tmp_path / "registry")
    assert len(reg2.list_verifiers()) == 1
    assert reg2.list_verifiers()[0].name == "math"
