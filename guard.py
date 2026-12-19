"""Typed slot extraction and the slot guard G.

A candidate is rejected when any slot type present in either prompt
disagrees (numbers, negation and, for the medical setting, entity lexicons).
"""
import re

from .text import normalise_en

EN_NEGATIONS = {"not", "no", "never", "dont", "doesnt", "didnt", "cant", "cannot",
                "wont", "isnt", "arent", "without", "nor"}
FA_NEGATIONS = ["ندارم", "نباید", "نمی", "نیست", "ندارد"]
_DIGITS = re.compile(r"\d+")       # matches Persian and Latin digits


def numbers(text: str) -> frozenset:
    return frozenset(_DIGITS.findall(text))


def has_negation_en(text: str) -> bool:
    return len(set(normalise_en(text).replace("n t", "nt").split()) & EN_NEGATIONS) > 0


def slots_en(text: str) -> dict:
    return {"n": numbers(text), "neg": has_negation_en(text)}


def _whole_word(term: str):
    return re.compile(r"(?<![\w\u200c])" + re.escape(term) + r"(?![\w\u200c])")


class PersianSlotExtractor:
    """Whole-word lexicon matching for body sites, symptoms, drugs and patient groups."""

    def __init__(self, lexicons: dict):
        self.lex = {t: [(w, _whole_word(w)) for w in words] for t, words in lexicons.items()}

    def __call__(self, text: str) -> dict:
        out = {t: frozenset(w for w, rx in L if rx.search(text)) for t, L in self.lex.items()}
        out["n"] = numbers(text)
        out["neg"] = any(w in text for w in FA_NEGATIONS)
        return out


def guard_pass(slots_a: dict, slots_b: dict) -> bool:
    """True when every slot type agrees."""
    return all(slots_a[t] == slots_b[t] for t in slots_a)
