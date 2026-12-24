from .core.version import PACKAGE_VERSION
from .core import VerifyResult, Diagnosis, BaseVerifier
from .verifiers import (
    MathVerifier, CodeVerifier, LLMJudgeVerifier,
    RegexVerifier, JSONVerifier, TagFormatVerifier,
)
from .compose import VerifierPipeline, WeightedVerifier
from .audit import AuditEngine, AuditReport
from .registry import VerifierRegistry, RegistryEntry
from .rewards import reward_function, async_reward_function

__version__ = PACKAGE_VERSION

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
