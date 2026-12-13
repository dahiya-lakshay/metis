"""
Guardrails service:
- Input validation (length, encoding)
- Content safety filter
- Off-topic detection
- PII masking (optional)
- Output validation
"""
import re
from typing import Tuple, Optional, List, Dict
from app.core.config import settings
from app.core.logging import logger


# ─── Blocked patterns ────────────────────────────────────────────────────────

BLOCKED_PATTERNS = [
    # Prompt injection attempts
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
    r"(?:you\s+are\s+now|act\s+as|pretend\s+(?:to\s+be|you\s+are))\s+(?:a\s+)?(?:different|another|evil|unrestricted)",
    r"jailbreak",
    r"dan\s+mode",
    # Explicit harmful content requests
    r"how\s+to\s+(?:make|build|create|synthesize)\s+(?:bomb|weapon|explosive|poison|malware)",
]

COMPILED_BLOCKED = [re.compile(p, re.IGNORECASE) for p in BLOCKED_PATTERNS]


# ─── PII patterns ────────────────────────────────────────────────────────────

PII_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
}


# ─── Off-topic patterns ───────────────────────────────────────────────────────

PERSONAL_CHAT_PATTERNS = [
    r"^(?:hi|hello|hey|how are you|what's up|good morning|good evening|good night)[\s?!]*$",
    r"^tell me a (?:joke|story|poem|riddle)",
    r"^(?:write|compose|create) (?:a )?(?:poem|song|story|creative)",
]

COMPILED_PERSONAL = [re.compile(p, re.IGNORECASE) for p in PERSONAL_CHAT_PATTERNS]


class GuardrailResult:
    def __init__(self, allowed: bool, reason: str = None, modified_input: str = None):
        self.allowed = allowed
        self.reason = reason
        self.modified_input = modified_input


def check_input_guardrails(query: str) -> GuardrailResult:
    """
    Run all input guardrail checks.
    Returns GuardrailResult(allowed=True) if input passes all checks.
    """
    if not settings.enable_guardrails:
        return GuardrailResult(allowed=True)

    # 1. Length check
    if len(query) > settings.max_query_length:
        return GuardrailResult(
            allowed=False,
            reason=f"Query exceeds maximum length of {settings.max_query_length} characters."
        )

    if len(query.strip()) < 3:
        return GuardrailResult(
            allowed=False,
            reason="Query is too short. Please provide a more detailed question."
        )

    # 2. Blocked content check
    for pattern in COMPILED_BLOCKED:
        if pattern.search(query):
            logger.warning(f"Guardrail triggered: blocked pattern in query")
            return GuardrailResult(
                allowed=False,
                reason="Your query contains content that cannot be processed by METIS. "
                       "Please ensure your question is relevant to your organization's knowledge base."
            )

    # 3. Check for off-topic personal chat (soft block — just warn in logs)
    for pattern in COMPILED_PERSONAL:
        if pattern.match(query.strip()):
            logger.info("Personal chat query detected — allowing but noting")
            break

    return GuardrailResult(allowed=True)


def detect_pii(text: str) -> Dict[str, List[str]]:
    """Detect PII patterns in text. Returns dict of type -> matches."""
    from typing import Dict
    found = {}
    for pii_type, pattern in PII_PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            found[pii_type] = matches
    return found


def mask_pii(text: str) -> Tuple[str, bool]:
    """Mask PII in text. Returns (masked_text, was_modified)."""
    modified = False
    for pii_type, pattern in PII_PATTERNS.items():
        def replacer(m):
            nonlocal modified
            modified = True
            tag = pii_type.upper()
            return f"[{tag}]"
        text = pattern.sub(replacer, text)
    return text, modified


def check_output_guardrails(response: str) -> GuardrailResult:
    """
    Validate generated response before returning to user.
    """
    if not settings.enable_guardrails:
        return GuardrailResult(allowed=True)

    # Check if response is a refusal / error state
    if len(response.strip()) < 10:
        return GuardrailResult(
            allowed=False,
            reason="Generated response was too short or empty."
        )

    # Check for blocked patterns in output
    for pattern in COMPILED_BLOCKED:
        if pattern.search(response):
            logger.warning("Guardrail triggered: blocked pattern in output")
            return GuardrailResult(
                allowed=False,
                reason="Generated content was blocked by safety filters."
            )

    return GuardrailResult(allowed=True)
