from dataclasses import dataclass, field
from loguru import logger

from backend.config import settings
from backend.guardrails.pci import has_pci
from backend.guardrails.profanity_guard import has_profanity
from backend.guardrails.pii_phi import has_pii, redact_phi, redact_pii_and_phi

_BLOCK_MESSAGES = {
    "pci": (
        "Your message appears to contain payment card information. "
        "Please never share card numbers or CVV codes in a support chat. "
        "Remove the payment details and rephrase your question."
    ),
    "pii": (
        "Your message contains personal information (such as a name, phone number, "
        "email address, or government ID). Please rephrase your question without "
        "including personal details so we can assist you."
    ),
    "profanity": (
        "Your message contains language that violates our support guidelines. "
        "Please rephrase your question respectfully and we'll be happy to help."
    ),
}


@dataclass
class ScanResult:
    blocked: bool
    user_message: str | None
    sanitized_issue: str
    sanitized_symptoms: str
    triggers: list[str] = field(default_factory=list)


def scan_input(issue_description: str, symptoms: str) -> ScanResult:
    """
    Scan user input before retrieval.
    PCI / PII / profanity → block.
    PHI → redact and continue.
    """
    if not settings.guardrails_enabled:
        return ScanResult(
            blocked=False, user_message=None,
            sanitized_issue=issue_description, sanitized_symptoms=symptoms,
        )

    combined = f"{issue_description} {symptoms}"

    if settings.guardrails_block_pci and has_pci(combined):
        logger.warning("Guardrail BLOCK [PCI] detected in input.")
        return ScanResult(
            blocked=True, user_message=_BLOCK_MESSAGES["pci"],
            sanitized_issue=issue_description, sanitized_symptoms=symptoms,
            triggers=["pci"],
        )

    if settings.guardrails_block_profanity and has_profanity(combined):
        logger.warning("Guardrail BLOCK [profanity] detected in input.")
        return ScanResult(
            blocked=True, user_message=_BLOCK_MESSAGES["profanity"],
            sanitized_issue=issue_description, sanitized_symptoms=symptoms,
            triggers=["profanity"],
        )

    if settings.guardrails_block_pii and has_pii(combined):
        logger.warning("Guardrail BLOCK [PII] detected in input.")
        return ScanResult(
            blocked=True, user_message=_BLOCK_MESSAGES["pii"],
            sanitized_issue=issue_description, sanitized_symptoms=symptoms,
            triggers=["pii"],
        )

    sanitized_issue = issue_description
    sanitized_symptoms = symptoms
    triggers = []

    if settings.guardrails_redact_phi:
        sanitized_issue = redact_phi(issue_description)
        sanitized_symptoms = redact_phi(symptoms)
        if sanitized_issue != issue_description or sanitized_symptoms != symptoms:
            logger.info("Guardrail REDACT [PHI] applied to input.")
            triggers.append("phi_redacted")

    return ScanResult(
        blocked=False, user_message=None,
        sanitized_issue=sanitized_issue, sanitized_symptoms=sanitized_symptoms,
        triggers=triggers,
    )


def scan_output(text: str) -> str:
    """
    Scan LLM response before returning to the user.
    Redacts any PII or PHI that may have leaked from document chunks.
    """
    if not settings.guardrails_enabled:
        return text
    sanitized = redact_pii_and_phi(text)
    if sanitized != text:
        logger.info("Guardrail REDACT [PII/PHI] applied to output.")
    return sanitized
