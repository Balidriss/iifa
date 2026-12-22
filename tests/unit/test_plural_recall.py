"""Recall finds a plural by its singular and the singular by its plural,
counts a term once, and never turns a verb or a name into another word."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from iifa.recall.engine import RecallEngine
from iifa.scopes import Visibility
from iifa.store.repo import FACT_INDEX, FACT_INDEX_VERSION, Store
from iifa.tokens import ConservativeTokenizer

SCOPE = "user:alice"
VIEW = Visibility.of_scope(SCOPE)


def add(store: Store, statement: str, **extra: Any) -> str:
    return store.add_fact(scopes=[SCOPE], statement=statement, origin="explicit", **extra).id


def recall(store: Store, query: str) -> list[dict[str, Any]]:
    engine = RecallEngine(store, ConservativeTokenizer())
    items: list[dict[str, Any]] = engine.recall(query, view=VIEW, budget_tokens=4000)["items"]
    return items


def test_a_singular_question_finds_a_plural_fact_and_back(store: Store) -> None:
    plural = add(store, "Lucas prend des antibiotiques le matin.")
    single = add(store, "Nadia garde un tuyau d'arrosage au garage.")
    assert [i["id"] for i in recall(store, "antibiotique")] == [plural]
    assert [i["id"] for i in recall(store, "tuyaux")] == [single]


def test_a_plural_question_finds_both_and_counts_its_term_once(store: Store) -> None:
    """The plural fact indexes « antibiotiques » and « antibiotique »: the
    question's term and its singular both hit it, and it counts once."""
    plural = add(store, "Lucas prend des antibiotiques le matin.")
    single = add(store, "Nadia prend un antibiotique le soir.")
    items = recall(store, "antibiotiques")
    assert [i["id"] for i in items] == [plural, single]
    # each names the question's own word, the singular weighing a little less
    assert all(i["why"] == "query term 'antibiotiques'" for i in items)


def test_a_verb_never_becomes_a_preposition(store: Store) -> None:
    add(store, "Nadia va chez le dentiste une fois par an.")
    assert recall(store, "pars") == []


def test_a_name_never_becomes_another_name(store: Store) -> None:
    luca = store.create_node(scopes=[SCOPE], name="Luca", kind="person")
    add(store, "Luca répare des vélos.", node_id=luca.id)
    assert all("luca" not in i["why"] for i in recall(store, "Lucas"))
    assert all("luca" not in i["why"] for i in recall(store, "lucas"))


def test_a_third_person_verb_finds_its_root(store: Store) -> None:
    """The case a function word used to carry by luck: "works" is found by "work"."""
    works = add(store, "Karim now works as an architect.")
    add(store, "Karim prefers coffee.")
    assert recall(store, "What does Karim work as?")[0]["id"] == works


def test_exact_words_outrank_a_lone_singular_whatever_the_order(store: Store) -> None:
    """Every form keeps its true document frequency: ten facts saying the
    question's own word come before the one saying only its singular."""
    single = add(store, "Nadia prend un antibiotique le soir.")
    plural = [add(store, f"Le patient {i} reçoit des antibiotiques.") for i in range(10)]
    items = recall(store, "antibiotiques")
    assert [i["id"] for i in items[:10]] == sorted(plural, key=[i["id"] for i in items].index)
    assert items[-1]["id"] == single


def test_a_lowercase_name_in_a_fact_never_becomes_another_name(store: Store) -> None:
    luca = store.create_node(scopes=[SCOPE], name="Luca", kind="person")
    add(store, "rendez-vous avec lucas mardi")
    assert [i["id"] for i in recall(store, "Luca")] == [luca.id]
    assert store.postings(["luca"], VIEW) == [] or all(
        p.kind == "node" for p in store.postings(["luca"], VIEW)
    )


def test_a_word_of_a_full_name_is_never_folded(store: Store) -> None:
    rossi = store.create_node(scopes=[SCOPE], name="Luca Rossi", kind="person")
    fact = add(store, "Luca Rossi répare des vélos.", node_id=rossi.id)
    found = {i["id"] for i in recall(store, "que fait lucas ?")}
    assert fact not in found and rossi.id not in found


def test_a_store_indexed_before_is_reindexed_once_at_open(tmp_path: Path) -> None:
    path = tmp_path / "m.db"
    with Store(path, "k") as old:
        fact = add(old, "Lucas prend des antibiotiques le matin.")
        # the document as an older index wrote it: no marked singulars
        old._unindex(fact)
        old._index(fact, "fact", "Lucas prend des antibiotiques le matin.", [SCOPE])
        old.set_state(FACT_INDEX, "1")
        assert recall(old, "antibiotique") == []
    with Store(path, "k") as new:
        assert [i["id"] for i in recall(new, "antibiotique")] == [fact]
        assert new.get_state(FACT_INDEX) == FACT_INDEX_VERSION
