from better_profanity import profanity as _profanity

_profanity.load_censor_words()


def has_profanity(text: str) -> bool:
    return _profanity.contains_profanity(text)
