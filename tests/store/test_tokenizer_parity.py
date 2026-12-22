"""The Python query tokenizer and FTS5's unicode61 must agree on every script,
otherwise a query could miss what the index holds."""

from __future__ import annotations

import pytest

from iifa.recall.tokenizer import plural_forms, tokenize
from iifa.scopes import Visibility
from iifa.store.repo import Store
from tests.fixtures.corpus import SAMPLES


@pytest.mark.parametrize("language", sorted(SAMPLES))
def test_every_query_token_is_an_indexed_term(store: Store, language: str) -> None:
    text = SAMPLES[language]
    fact = store.add_fact(scopes=["user:alice"], statement=text, origin="explicit")
    indexed = store.indexed_terms(fact.id)
    for token in tokenize(text):
        assert token in indexed, (token, indexed)
    # and searching with those tokens finds the document
    view = Visibility.of_scope("user:alice")
    for token in tokenize(text):
        assert [p.doc_id for p in store.postings([token], view)] == [fact.id]


def test_document_length_agrees_with_fts5(store: Store) -> None:
    """FTS5 holds the document's own tokens and the singulars of its plurals;
    its length, what BM25 reads, is its own tokens alone."""
    text = SAMPLES["mixed"]
    fact = store.add_fact(scopes=["user:alice"], statement=text, origin="explicit")
    assert store.indexed_terms(fact.id) == set(tokenize(text)) | set(plural_forms(text))
    (row,) = store.execute("SELECT ntok FROM lex_docs WHERE doc_id = ?", (fact.id,)).fetchall()
    assert row["ntok"] == len(tokenize(text))
