"""Query-side tokenization, aligned with FTS5's ``unicode61 remove_diacritics 2``.

Documents are tokenized by SQLite; queries by this module. The two must agree
on ordinary text in every script the store may hold, and a test checks that
every token this function produces for the multilingual fixtures is a term
FTS5 indexed for the same text.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable
from functools import cache

from iifa.language import (
    QUERY_FUNCTION_WORDS,
    UNDETERMINED,
    function_words,
    leaning,
    sentences,
)

__all__ = [
    "SINGULAR_MARK",
    "normalize",
    "plural_forms",
    "query_plurals",
    "query_terms",
    "singular",
    "tokenize",
]


_LATIN_LIMIT = 0x250  # Basic Latin, Latin-1 and Latin Extended-A/B


def _fold(text: str) -> str:
    """Lower-case, and strip diacritics from Latin letters only - exactly what
    ``unicode61 remove_diacritics 2`` does. Marks on other scripts (Japanese
    dakuten, Arabic harakat) are part of the letter and stay."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFC", text):
        if ord(ch) < 128:
            out.append(ch.lower())
            continue
        decomposed = unicodedata.normalize("NFD", ch)
        if ord(decomposed[0]) < _LATIN_LIMIT:
            out.append("".join(c for c in decomposed if unicodedata.category(c) != "Mn").lower())
        else:
            out.append(ch.lower())
    return "".join(out)


def tokenize(text: str) -> list[str]:
    """Lower-cased, diacritics-stripped tokens split on anything not alphanumeric."""
    tokens: list[str] = []
    current: list[str] = []
    for ch in _fold(text):
        if ch.isalnum():
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def normalize(text: str) -> str:
    """The canonical form of a name or alias for exact-but-forgiving matching."""
    return " ".join(tokenize(text))


_WORD = re.compile(r"[^\W_]+")
# spelt like a function word, and a word a question often means: never dropped
_MEANT = frozenset({"été"})


@cache
def _query_function_words(language: str) -> frozenset[str]:
    return (function_words(language) | QUERY_FUNCTION_WORDS.get(language, frozenset())) - _MEANT


def query_terms(query: str, known: Callable[[Iterable[str]], set[str]] | None = None) -> list[str]:
    """The lexical terms of a query: its tokens without the function words of
    its language (``leaning``), compared as written, so "sûr" is not "sur". A
    query whose language cannot be told loses no word: "Karim's son" keeps
    "son". A function word stays when it is written with a capital inside a
    sentence, or when ``known`` says it is a name (the whole name or an alias
    of a node the reader sees: "will" for Will), and a query made of function
    words only keeps them all."""
    terms = tokenize(query)
    language = leaning(query)
    if language == UNDETERMINED:
        return terms
    dropped = _query_function_words(language)
    tokens: list[str] = []
    goes: list[bool] = []  # whether each token is a function word to drop
    text = unicodedata.normalize("NFC", query)
    for start, end in sentences(text):
        for index, word in enumerate(_WORD.findall(text[start:end])):
            named = index > 0 and len(word) > 1 and word[0].isupper()  # not "I"
            for token in tokenize(word):
                tokens.append(token)
                goes.append(not named and word.lower() in dropped)
    if known is not None and any(goes):
        _keep_names(tokens, goes, known)
    kept = [t for t, go in zip(tokens, goes, strict=True) if not go]
    return kept or terms


# a final s that is no plural mark: "process", "virus", "analysis"
_NOT_PLURAL = ("ss", "us", "is")
# the x of a plural: "eaux", "tuyaux", "jeux", "bijoux"
_X_PLURAL = ("aux", "eux", "oux")
# words ending in s that are no plural, and whose stem is another word:
# "pays" is not "pay", "mois" not "moi", "pars" not "par"
_INVARIABLE = frozenset(
    {
        "bois", "bras", "concours", "corps", "cours", "discours", "fils", "mois",
        "pars", "pays", "secours", "temps", "vers",
        "always", "news", "perhaps", "series", "species", "sometimes",
    }
)  # fmt: skip
_SHORTEST_STEM = 3


@cache
def _function_tokens() -> frozenset[str]:
    """Every language's function words as tokens (folded like a document)."""
    return frozenset(t for word in function_words() for t in tokenize(word))


def singular(token: str) -> str | None:
    """The form a plural token is also searched and indexed as, the same in
    every language so a document and a question always agree: a final s
    goes (not after s, u or i: "process", "virus", "analysis"), and the x of
    "aux", "eux" and "oux" ("eaux" is "eau", "tuyaux" is "tuyau"). None for a
    token that is no such plural, a stem shorter than three letters, a word
    whose final s is no plural mark and whose stem is another word ("pays",
    "mois", "pars"), or one where a function word is either side ("this").
    Only ASCII letters, as a document's Latin words fold to."""
    if not (token.isascii() and token.isalpha()):
        return None
    plural = token.endswith(_X_PLURAL) or (token.endswith("s") and not token.endswith(_NOT_PLURAL))
    if not plural or token in _INVARIABLE:
        return None
    stem = token[:-1]
    function = _function_tokens()
    if len(stem) < _SHORTEST_STEM or stem in function or token in function:
        return None
    return stem


def _lower_words(text: str) -> Iterable[str]:
    """The words of ``text`` not written with a capital: a capitalised word
    may be a name ("Lucas" is not a plural of "Luca"), wherever it stands."""
    return (w for w in _WORD.findall(unicodedata.normalize("NFC", text)) if not w[0].isupper())


# what marks a document's singular of its own plural: a token no text
# tokenizes to, so "lucas" never puts the word "luca" in the index
SINGULAR_MARK = "0s"


def plural_forms(text: str) -> list[str]:
    """The marked singulars a document indexes beside its own words, once
    each, in order: "antibiotiques" adds ``antibiotique0s``. A marked form is
    no word: only a question's singular looks for it, so a plural is found by
    its singular without ever becoming that word ("lucas" never reads
    "luca"). The document's own words stay: nothing exact is lost."""
    forms: dict[str, None] = {}
    for word in _lower_words(text):
        for token in tokenize(word):
            stem = singular(token)
            if stem is not None:
                forms.setdefault(stem + SINGULAR_MARK)
    return list(forms)


def query_plurals(
    query: str, terms: Iterable[str], name_words: Callable[[Iterable[str]], set[str]] | None = None
) -> dict[str, str]:
    """What a query's terms are also searched as, mapped to the term each
    comes from: a plural term's singular (it finds the documents that say
    the singular) and a singular-looking term's marked form (it finds the
    documents whose plural it is, ``plural_forms``). Never for a word written
    with a capital, nor when ``name_words`` says the term or its singular is
    a word of a node's name or alias ("lucas" never finds Luca, nor Luca
    Rossi)."""
    wanted = set(terms)
    words = {t for w in _lower_words(query) for t in tokenize(w) if t in wanted}
    stems = {t: singular(t) for t in words}
    names = name_words({*words, *(s for s in stems.values() if s)}) if name_words else set()
    alternatives: dict[str, str] = {}
    for token in sorted(words):
        stem = stems[token]
        if token in names or (stem is not None and stem in names):
            continue
        if stem is None:
            alternatives[token + SINGULAR_MARK] = token
        elif stem not in wanted:
            alternatives[stem] = token
    return alternatives


NAME_WORDS = 4  # the longest run of words a name is looked up as


def _keep_names(
    tokens: list[str], goes: list[bool], known: Callable[[Iterable[str]], set[str]]
) -> None:
    """Keep every token of a run of up to ``NAME_WORDS`` tokens, holding one to
    drop, that ``known`` says is a name ("will", "the who", "la rochelle").
    One call to ``known`` for every run."""
    runs: dict[str, list[range]] = {}
    for size in range(1, NAME_WORDS + 1):
        for start in range(len(tokens) - size + 1):
            span = range(start, start + size)
            if any(goes[i] for i in span):
                runs.setdefault(" ".join(tokens[i] for i in span), []).append(span)
    for form in known(runs):
        for span in runs.get(form, []):
            for i in span:
                goes[i] = False
