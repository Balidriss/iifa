"""Query tokenization: case, accents and scripts; the terms a query keeps."""

from __future__ import annotations

import unicodedata

from iifa.language import UNDETERMINED, detect, leaning
from iifa.recall.tokenizer import normalize, query_terms, tokenize


def test_tokenize_folds_case_and_diacritics() -> None:
    assert tokenize("Émilie préfère les RÉPONSES courtes") == [
        "emilie",
        "prefere",
        "les",
        "reponses",
        "courtes",
    ]


def test_tokenize_splits_on_punctuation_and_keeps_digits() -> None:
    assert tokenize("Karim (كريم) said: 3月 — mars 2026!") == [
        "karim",
        "كريم",
        "said",
        "3月",
        "mars",
        "2026",
    ]


def test_tokenize_handles_cyrillic_and_empty() -> None:
    assert tokenize("Карим — руководит.") == ["карим", "руководит"]
    assert tokenize("   ") == []


def test_normalize_is_stable_for_name_matching() -> None:
    assert normalize("  Solar   Project ") == normalize("solar-project") == "solar project"
    assert normalize("Émilie") == "emilie"


# --------------------------------------------------------------------------- query terms


def test_query_terms_leave_out_the_function_words_of_the_question_language() -> None:
    sentence = "Le voisin Morel garde la clé du chalet et arrose les plantes."
    assert query_terms(sentence) == [
        "voisin",
        "morel",
        "garde",
        "cle",
        "chalet",
        "arrose",
        "plantes",
    ]


def test_query_terms_keep_a_word_that_is_a_function_word_only_elsewhere() -> None:
    # "son" is French for "his"; in an English question it is a word
    assert detect("is my son tall") == "en"
    assert query_terms("is my son tall") == ["son", "tall"]


def test_a_question_with_no_evidence_of_its_language_loses_no_word() -> None:
    for query, terms in (
        ("Karim's son", ["karim", "s", "son"]),
        ("Alice's van", ["alice", "s", "van"]),
    ):
        assert leaning(query) == UNDETERMINED
        assert query_terms(query) == terms


def test_an_accent_is_enough_to_lean_to_a_language() -> None:
    query = "procédure fermeture en hiver"
    assert detect(query) == UNDETERMINED and leaning(query) == "fr"
    assert query_terms(query) == ["procedure", "fermeture", "hiver"]


def test_a_word_is_compared_with_the_lists_as_written() -> None:
    # "sûr" folds to the listed "sur", and is not it
    assert query_terms("Karim est sûr du prix") == ["karim", "sur", "prix"]
    # "été" is a summer more often than a past participle in a question
    assert query_terms("Où part Karim cet été ?") == ["part", "karim", "cet", "ete"]


def test_a_capitalised_word_inside_a_sentence_is_a_name_and_stays() -> None:
    assert query_terms("What does Will like?") == ["will", "like"]
    assert query_terms("Will it rain tomorrow?") == ["rain", "tomorrow"]


def test_a_question_of_function_words_only_keeps_them_all() -> None:
    assert query_terms("Who is she?") == ["who", "is", "she"]
    assert query_terms("Will") == ["will"]
    assert query_terms("") == []


def test_a_script_without_function_word_lists_keeps_every_term() -> None:
    assert query_terms("Что любит Иван?") == ["что", "любит", "иван"]


def test_a_function_word_that_names_a_known_node_stays() -> None:
    def known(words: object) -> set[str]:
        return {"will"} & set(words)  # type: ignore[call-overload]

    assert query_terms("when is the birthday of will") == ["birthday"]
    assert query_terms("when is the birthday of will", known) == ["birthday", "will"]
    assert query_terms("Will and Grace are where?", known) == ["will", "grace"]
    assert query_terms("Where does Dr. Will live?", known) == ["dr", "will", "live"]


def test_a_spanish_question_is_not_read_as_french() -> None:
    query = "¿Dónde vive la madre de Ana en el sur?"
    assert leaning(query) == "es"
    assert query_terms(query) == ["donde", "vive", "madre", "ana", "sur"]
    # as many French as Spanish function words: nothing is dropped
    assert leaning("casa de la playa en el sur") == UNDETERMINED


def test_a_name_made_of_function_words_stays_whole() -> None:
    names = {"the who", "la rochelle", "le pen"}

    def known(words: object) -> set[str]:
        return names & set(words)  # type: ignore[call-overload]

    assert query_terms("when do the who play", known) == ["the", "who", "play"]
    assert query_terms("La Rochelle est loin ?", known) == ["la", "rochelle", "loin"]
    assert query_terms("Le Pen est où ?", known) == ["le", "pen"]
    assert query_terms("when do the who play") == ["play"]


def test_an_accent_in_a_name_says_nothing_of_the_question() -> None:
    assert leaning("Did Zoé's son call?") == UNDETERMINED
    assert query_terms("Did Zoé's son call?") == ["did", "zoe", "s", "son", "call"]


def test_the_shortest_articles_and_pronouns_are_function_words_too() -> None:
    assert query_terms("Do I have a meeting with the dentist?") == ["meeting", "dentist"]
    query = "Est-ce que j'ai un rendez-vous chez le dentiste ?"
    assert query_terms(query) == ["rendez", "dentiste"]
    # "tu" and "un" are Spanish too: a tie, never Spanish
    assert leaning("Tu as un chat ?") == UNDETERMINED


def test_a_decomposed_question_is_read_as_its_composed_form() -> None:
    composed = "procédure fermeture en hiver"
    decomposed = unicodedata.normalize("NFD", composed)
    assert decomposed != composed and leaning(decomposed) == "fr"
    assert query_terms(decomposed) == query_terms(composed) == ["procedure", "fermeture", "hiver"]
