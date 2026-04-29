from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
from loguru import logger

_analyzer: AnalyzerEngine | None = None
_anonymizer: AnonymizerEngine | None = None

_PII_ENTITIES = [
    "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER",
    "US_SSN", "US_BANK_NUMBER", "US_PASSPORT", "US_DRIVER_LICENSE",
]
_PHI_ENTITIES = ["MEDICAL_LICENSE", "US_HEALTHCARE_NPI"]


def _get_analyzer() -> AnalyzerEngine:
    global _analyzer
    if _analyzer is None:
        logger.info("Loading Presidio AnalyzerEngine...")
        _analyzer = AnalyzerEngine()
        logger.info("Presidio ready.")
    return _analyzer


def _get_anonymizer() -> AnonymizerEngine:
    global _anonymizer
    if _anonymizer is None:
        _anonymizer = AnonymizerEngine()
    return _anonymizer


def has_pii(text: str) -> bool:
    results = _get_analyzer().analyze(text=text, entities=_PII_ENTITIES, language="en")
    return len(results) > 0


def redact_phi(text: str) -> str:
    results = _get_analyzer().analyze(text=text, entities=_PHI_ENTITIES, language="en")
    if not results:
        return text
    return _get_anonymizer().anonymize(text=text, analyzer_results=results).text


def redact_pii_and_phi(text: str) -> str:
    """Redact both PII and PHI — used on LLM output to prevent data leakage."""
    results = _get_analyzer().analyze(
        text=text, entities=_PII_ENTITIES + _PHI_ENTITIES, language="en"
    )
    if not results:
        return text
    return _get_anonymizer().anonymize(text=text, analyzer_results=results).text
