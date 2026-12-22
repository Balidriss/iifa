"""A plural is found by its singular and the singular by its plural, the
same rule on both sides, without losing an exact match or a name."""

from __future__ import annotations

import pytest

from iifa.recall.tokenizer import SINGULAR_MARK, plural_forms, query_plurals, singular, tokenize


@pytest.mark.parametrize(
    ("token", "stem"),
    [
        ("antibiotiques", "antibiotique"),
        ("dents", "dent"),
        ("works", "work"),
        ("eaux", "eau"),
        ("tuyaux", "tuyau"),
        ("jeux", "jeu"),
        ("bijoux", "bijou"),
    ],
)
def test_a_plural_has_its_singular(token: str, stem: str) -> None:
    assert singular(token) == stem


@pytest.mark.parametrize(
    "token",
    [
        "antibiotique",  # no plural
        "process",  # ss
        "virus",  # us
        "analysis",  # is
        "pars",  # "par" is another word
        "mois",  # "moi"
        "pays",  # "pay"
        "temps",
        "cours",
        "news",
        "this",  # a function word
        "les",
        "eux",  # too short a stem
        "bus",
        "водопроводчики",  # only ASCII letters
        "12s",
    ],
)
def test_no_singular_for_what_is_no_plural_or_would_be_another_word(token: str) -> None:
    assert singular(token) is None


def test_a_document_adds_marked_singulars_once_and_never_for_a_capital() -> None:
    text = "Lucas prend des antibiotiques ; antibiotiques et Tuyaux, les eaux."
    assert plural_forms(text) == [f"antibiotique{SINGULAR_MARK}", f"eau{SINGULAR_MARK}"]


def test_a_marked_form_is_never_a_word_a_text_tokenizes_to() -> None:
    """A document that says "lucas" never holds the word "luca"."""
    (form,) = plural_forms("rendez-vous avec lucas mardi")
    assert form == f"luca{SINGULAR_MARK}" and "luca" not in tokenize("rendez-vous avec lucas")


def test_a_query_searches_a_plural_s_singular_and_a_singular_s_marked_form() -> None:
    terms = ["pars", "japon", "antibiotiques", "dent"]  # "Japon": a capital, never folded
    found = query_plurals("Je pars au Japon, antibiotiques et dent ?", terms)
    assert found == {
        "antibiotique": "antibiotiques",
        f"dent{SINGULAR_MARK}": "dent",
        f"pars{SINGULAR_MARK}": "pars",  # finds no document: none indexes it
    }


def test_a_query_term_whose_singular_is_a_term_adds_only_the_marked_form() -> None:
    found = query_plurals("antibiotique antibiotiques", ["antibiotique", "antibiotiques"])
    assert found == {f"antibiotique{SINGULAR_MARK}": "antibiotique"}


def test_a_word_of_a_name_or_its_singular_is_never_folded() -> None:
    def name_words(words: object) -> set[str]:
        return {"luca", "thomas"} & set(words)  # type: ignore[call-overload]

    query = "lucas thomas dents"
    assert query_plurals(query, ["lucas", "thomas", "dents"], name_words) == {"dent": "dents"}
    assert query_plurals("Lucas Thomas", ["lucas", "thomas"]) == {}
