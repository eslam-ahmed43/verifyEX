from importlib.metadata import PackageNotFoundError, version as _version

from .core import VerifyResult, Diagnosis, BaseVerifier
from .verifiers import (
    MathVerifier, CodeVerifier, LLMJudgeVerifier,
    RegexVerifier, JSONVerifier, TagFormatVerifier,
)
from .compose import VerifierPipeline, WeightedVerifier
from .audit import AuditEngine, AuditReport
from .registry import VerifierRegistry, RegistryEntry
from .rewards import reward_function, async_reward_function

try:
    __version__ = _version("verifyEX")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "__version__",
    "VerifyResult", "Diagnosis", "BaseVerifier",
    "MathVerifier", "CodeVerifier", "LLMJudgeVerifier",
    "RegexVerifier", "JSONVerifier", "TagFormatVerifier",
    "VerifierPipeline", "WeightedVerifier",
    "AuditEngine", "AuditReport",
    "VerifierRegistry", "RegistryEntry",
    "reward_function", "async_reward_function",
]
