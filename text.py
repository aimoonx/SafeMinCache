"""Text normalisation and shingling (English and Persian).

These functions reproduce exactly the preprocessing used in the paper's
experiments. They are deliberately conservative: digits and negation
particles are never removed, so that a stage-0 (exact) hit is error-free.
"""
import re
import unicodedata

_PUNCT_EN = re.compile(r"[^\w\s]")
_PUNCT_FA = re.compile(r"[^\w\s\u200c]")      # keep the zero-width non-joiner
_SPACES = re.compile(r"\s+")


def normalise_en(text: str) -> str:
    """Lower-case, replace punctuation by spaces and collapse whitespace."""
    return _SPACES.sub(" ", _PUNCT_EN.sub(" ", text.lower())).strip()


def normalise_fa(text: str) -> str:
    """Persian: replace punctuation (keeping ZWNJ) by spaces, collapse whitespace."""
    return _SPACES.sub(" ", _PUNCT_FA.sub(" ", text)).strip()


def unify_persian(text: str) -> str:
    """Optional production normalisation for Persian input.

    Unifies Arabic and Persian forms of yeh and kaf and NFKC-normalises the
    string. (The synthetic test set of the paper is already written with the
    Persian forms, so the experiments do not need this step.)
    """
    text = unicodedata.normalize("NFKC", text)
    return text.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9")


def shingles(text: str, lang: str = "en") -> set:
    """Word 1- and 2-grams plus character 3-, 4- and 5-grams (prefixed with '#')."""
    t = normalise_en(text) if lang == "en" else normalise_fa(text)
    words = t.split()
    out = set(words) | {words[i] + " " + words[i + 1] for i in range(len(words) - 1)}
    for n in (3, 4, 5):
        out |= {"#" + t[i:i + n] for i in range(max(0, len(t) - n + 1))}
    return out


def word_set(shingle_set: set) -> set:
    """The word unigrams contained in a shingle set."""
    return {s for s in shingle_set if not s.startswith("#") and " " not in s}
