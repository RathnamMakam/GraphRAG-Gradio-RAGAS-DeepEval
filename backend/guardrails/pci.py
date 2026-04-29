import re

_CARD_PATTERNS = [
    re.compile(r'\b4[0-9]{3}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}\b'),      # Visa 16-digit
    re.compile(r'\b4[0-9]{12}(?:[0-9]{3})?\b'),                                         # Visa 13/16-digit compact
    re.compile(r'\b5[1-5][0-9]{2}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}\b'),  # Mastercard classic
    re.compile(r'\b2[2-7][0-9]{2}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}\b'),  # Mastercard 2xxx range
    re.compile(r'\b3[47][0-9]{2}[\s\-]?[0-9]{6}[\s\-]?[0-9]{5}\b'),                   # Amex
    re.compile(r'\b6(?:011|5[0-9]{2})[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}\b'),  # Discover
]


def has_pci(text: str) -> bool:
    return any(p.search(text) for p in _CARD_PATTERNS)
