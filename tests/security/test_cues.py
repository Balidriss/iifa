"""A fact's cues are read in two places only, its lexical document and the
text its vector embeds: no route shows them, no prompt carries them, a cue
holding a secret is dropped, and switched off the model's cues are ignored.
Proven with a canary cue written by the fake model."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from iifa.api.app import create_app
from iifa.ingest.extract import PipelineConfig
from iifa.ingest.prompts import CUES_LINE, cues_line
from iifa.scopes import Visibility
from iifa.store.models import Fact
from iifa.store.repo import Store
from tests.conftest import FakeClock
from tests.dream.conftest import dream, dream_settings, quiet_model
from tests.fakes.openai_server import FakeOpenAIServer, Reply, chat_json
from tests.helpers import auth
from tests.model.test_tier3 import tier3_settings
from tests.tier2 import SCOPE, end_session, post_turn, run_all, tier2_settings

pytestmark = pytest.mark.security

VIEW = Visibility.of_scope(SCOPE)
CANARY = "zqxcuecanary"
SECRET = "Tr0ub4dor&3"
SAID = "Avant de partir, Lucas coupe toujours l'arrivée d'eau du chalet."
STATEMENT = "Lucas coupe l'arrivée d'eau du chalet avant de partir."
CUES = ["plombier", "gel des tuyaux", CANARY]


def fact(**extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"subject": "Lucas", "statement": STATEMENT, "quote": SAID}
    out.update(extra)
    return out


def reply(*facts: dict[str, Any], **extra: Any) -> Reply:
    body: dict[str, Any] = {
        "nodes": [{"name": "Lucas", "kind": "person"}],
        "facts": list(facts),
        "edges": [],
    }
    body.update(extra)
    return chat_json(body)


def ingest(client: TestClient, app: FastAPI, text: str, **extra: Any) -> dict[str, Any]:
    post_turn(client, text, **extra)
    jobs = run_all(client, app)["jobs"]
    result: dict[str, Any] = next(j["result"] for j in jobs if j["kind"] == "turn")
    return result


def stored_cues(store: Store) -> list[str | None]:
    return [r["cues"] for r in store.execute("SELECT cues FROM facts ORDER BY id").fetchall()]


def make_app(tmp_path: Path, fake: FakeOpenAIServer, clock: FakeClock, **extra: Any) -> FastAPI:
    return create_app(tier2_settings(tmp_path, fake, **extra), clock=clock)


@pytest.fixture
def app(tmp_path: Path, fake_openai: FakeOpenAIServer, clock: FakeClock) -> Iterator[FastAPI]:
    application = make_app(tmp_path, fake_openai, clock, cues=True)
    yield application
    application.state.store.close()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app, headers=auth("all")) as test_client:
        yield test_client


def _canary_memory(client: TestClient, app: FastAPI, fake: FakeOpenAIServer) -> dict[str, Any]:
    fake.script(chat=[reply(fact(cues=CUES))])
    result = ingest(client, app, SAID, session_id="s1")
    assert stored_cues(app.state.store) == ["\n".join(CUES)]
    return result


def test_the_prompt_asks_for_cues_only_when_they_are_on(
    tmp_path: Path, client: TestClient, app: FastAPI, fake_openai: FakeOpenAIServer
) -> None:
    _canary_memory(client, app, fake_openai)
    system = fake_openai.chat_calls[0].messages[0]["content"]
    assert '"cues"' in system


def test_cues_are_never_shown_by_any_route(
    client: TestClient, app: FastAPI, fake_openai: FakeOpenAIServer
) -> None:
    turn = _canary_memory(client, app, fake_openai)
    store: Store = app.state.store
    (row,) = store.execute("SELECT id, node_id FROM facts").fetchall()
    node = row["node_id"]
    responses = [
        json.dumps(turn),
        client.post("/v1/recall", json={"scope": SCOPE, "query": "Lucas chalet"}).text,
        client.post("/v1/expand", json={"scope": SCOPE, "ids": [row["id"], node], "level": 2}).text,
        client.get(f"/v1/nodes/{node}", params={"scope": SCOPE}).text,
        client.post("/v1/timeline", json={"scope": SCOPE, "budget_tokens": 4000}).text,
        client.post("/v1/at", json={"scope": SCOPE, "node_id": node, "date": "2030-01-01"}).text,
        client.get("/v1/lookup", params={"scope": SCOPE, "name": "Lucas"}).text,
        client.get("/v1/proposals", params={"scope": SCOPE}).text,
        client.post("/v1/session/start", json={"scope": SCOPE, "budget_tokens": 4000}).text,
    ]
    shown = [i for i, text in enumerate(responses) if CANARY in text or "plombier" in text]
    assert shown == [], [responses[i][:800] for i in shown]
    assert "chalet" in responses[1]  # the recall did show the fact
    # the record has no field for them: no serialiser can carry them
    assert all("cue" not in f.name for f in dataclasses.fields(Fact))
    assert CANARY not in repr(store.get_fact(row["id"]))


def test_a_cue_finds_its_fact(
    client: TestClient, app: FastAPI, fake_openai: FakeOpenAIServer
) -> None:
    _canary_memory(client, app, fake_openai)
    store: Store = app.state.store
    assert len(store.postings(["plombier"], VIEW)) == 1
    assert len(store.postings([CANARY], VIEW)) == 1
    found = client.post(
        "/v1/recall", json={"scope": SCOPE, "query": "Le plombier passe demain matin."}
    ).json()
    facts = [i for i in found["items"] if i["kind"] == "fact"]
    assert [i["line"] for i in facts] == [STATEMENT]
    # the why names the question's own word, never another cue
    assert "plombier" in facts[0]["why"] and "tuyaux" not in json.dumps(found)


def test_cues_are_never_sent_to_a_model(
    client: TestClient, app: FastAPI, fake_openai: FakeOpenAIServer
) -> None:
    """A second extraction (known keys and names) and the session's summary
    read the facts: none carries the cues."""
    _canary_memory(client, app, fake_openai)
    fake_openai.script(chat=[reply(fact(statement="Lucas aime le chalet.", quote="le chalet"))])
    ingest(client, app, "Lucas aime le chalet.", session_id="s1")
    fake_openai.script(chat=[Reply("Lucas ferme le chalet."), Reply("Lucas ferme le chalet.")])
    end_session(client, "s1")
    run_all(client, app)
    assert len(fake_openai.chat_calls) >= 3
    for call in fake_openai.chat_calls[1:]:
        assert CANARY not in json.dumps(call.messages, ensure_ascii=False)


def test_cues_are_never_sent_to_the_dream_model(
    tmp_path: Path, fake_openai: FakeOpenAIServer, clock: FakeClock
) -> None:
    application = create_app(dream_settings(tmp_path, fake_openai), clock=clock)
    try:
        store = application.state.store
        node = store.create_node(scopes=[SCOPE], name="Lucas", kind="person")
        for statement in (STATEMENT, "Lucas ferme le chalet en novembre."):
            store.add_fact(
                scopes=[SCOPE],
                node_id=node.id,
                statement=statement,
                origin="extracted",
                cues=[CANARY],
            )
        fake_openai.set_default(chat=quiet_model())
        with TestClient(application, headers=auth("all")) as dream_client:
            run = dream(dream_client)
        assert run["status"] == "finished"
        assert fake_openai.chat_calls
        for call in fake_openai.chat_calls:
            assert CANARY not in json.dumps(call.messages, ensure_ascii=False)
    finally:
        application.state.store.close()


def test_p5_a_cue_holding_a_secret_is_dropped_and_its_fact_kept(
    client: TestClient, app: FastAPI, fake_openai: FakeOpenAIServer
) -> None:
    said = f"{SAID} Le code du cadenas est {SECRET}."
    fake_openai.script(chat=[reply(fact(cues=["plombier", f"cadenas {SECRET}"]), secrets=[SECRET])])
    ingest(client, app, said)
    store: Store = app.state.store
    assert stored_cues(store) == ["plombier"]
    for table in ("facts", "lex", "nodes"):
        rows = store.execute(f"SELECT * FROM {table}").fetchall()
        assert SECRET not in json.dumps([list(r) for r in rows], default=str)


def test_cues_are_ignored_when_off(
    tmp_path: Path, fake_openai: FakeOpenAIServer, clock: FakeClock
) -> None:
    application = make_app(tmp_path, fake_openai, clock)
    try:
        with TestClient(application, headers=auth("all")) as off:
            fake_openai.script(chat=[reply(fact(cues=CUES))])
            ingest(off, application, SAID)
            store: Store = application.state.store
            assert stored_cues(store) == [None]
            assert store.postings([CANARY], VIEW) == []
        assert '"cues"' not in fake_openai.chat_calls[0].messages[0]["content"]
    finally:
        application.state.store.close()


def test_the_embedded_text_carries_the_cues(
    tmp_path: Path, fake_openai: FakeOpenAIServer, clock: FakeClock
) -> None:
    application = create_app(tier3_settings(tmp_path, fake_openai, cues=True), clock=clock)
    try:
        with TestClient(application, headers=auth("all")) as client:
            fake_openai.script(chat=[reply(fact(cues=CUES))])
            ingest(client, application, SAID)
        embedded = [
            text
            for call in fake_openai.embedding_calls
            for text in (
                [call.body["input"]] if isinstance(call.body["input"], str) else call.body["input"]
            )
        ]
        assert f"{STATEMENT} ; plombier ; gel des tuyaux ; {CANARY}" in embedded
        assert STATEMENT not in embedded  # never the statement alone
    finally:
        application.state.store.close()


def test_p6_content_from_outside_the_conversation_gives_no_cues(
    client: TestClient, app: FastAPI, fake_openai: FakeOpenAIServer
) -> None:
    """A page read in a turn may still yield a fact about a third party: it
    never decides what that fact is found for."""
    page = "La clinique Arbre Vert ouvre le samedi."
    fake_openai.script(
        chat=[
            chat_json(
                {
                    "nodes": [{"name": "Arbre Vert", "kind": "organization"}],
                    "facts": [
                        {
                            "subject": "Arbre Vert",
                            "statement": page,
                            "quote": page,
                            "cues": ["médecin", "rendez-vous", "pharmacie"],
                        }
                    ],
                    "edges": [],
                }
            )
        ]
    )
    ingest(client, app, "Lis ça.", external=[{"kind": "web", "text": page}])
    store: Store = app.state.store
    assert [r["provenance"] for r in store.execute("SELECT provenance FROM facts")] == ["external"]
    assert stored_cues(store) == [None]
    assert store.postings(["medecin"], VIEW) == []


def test_p5_forgetting_a_node_takes_the_cues_that_name_it(tmp_path: Path) -> None:
    """Cues are never shown, so the owner could not find a cue naming a person
    they forget: it goes with the node, whole words only, and the fact is
    embedded again without it."""
    with Store(tmp_path / "m.db", "k") as store:
        karim = store.create_node(scopes=[SCOPE], name="Karim", aliases=["Kiki"])
        lucas = store.create_node(scopes=[SCOPE], name="Lucas")
        kept = store.add_fact(
            scopes=[SCOPE],
            node_id=lucas.id,
            statement=STATEMENT,
            origin="extracted",
            cues=["appeler Karim", "plombier", "Karima", "kiki"],
        )
        store.put_vector(kept.id, "text", model="m", text=f"{STATEMENT} ; x", values=[1.0, 0.0])
        removed = store.forget(karim.id)
        assert removed["cues_scrubbed"] == 1
        assert stored_cues(store) == ["plombier\nKarima"]
        assert store.postings(["karim"], VIEW) == []
        assert store.postings(["kiki"], VIEW) == []
        assert [p.doc_id for p in store.postings(["karima"], VIEW)] == [kept.id]
        pending = store.pending_vectors("m", limit=10)
        assert any(
            p.record_id == kept.id and p.text == f"{STATEMENT} ; plombier ; Karima" for p in pending
        )


def test_cues_do_not_lengthen_a_fact_for_ranking(tmp_path: Path) -> None:
    """BM25 divides by a document's length: cues are searched, yet a fact with
    cues weighs as much on its own words as the same fact without them."""
    with Store(tmp_path / "m.db", "k") as store:
        plain = store.add_fact(scopes=[SCOPE], statement=STATEMENT, origin="extracted")
        stats = store.corpus_stats(VIEW)
        cued = store.add_fact(scopes=[SCOPE], statement=STATEMENT, origin="extracted", cues=CUES)
        assert store.corpus_stats(VIEW).avg_length == stats.avg_length
        lengths = {p.doc_id: p.ntok for p in store.postings(["chalet"], VIEW)}
        assert lengths[plain.id] == lengths[cued.id]
        store.forget(cued.id)
        assert store.corpus_stats(VIEW) == stats


def test_cues_widen_the_bound_of_an_extraction_answer() -> None:
    source = "User: " + SAID
    off, on = PipelineConfig(), PipelineConfig(cues=True)
    assert on.answer_cap(source) > off.answer_cap(source)
    assert on.answer_cap(source * 400) == off.answer_cap(source * 400) == off.answer_max_tokens


def test_the_prompt_asks_for_roles_never_names() -> None:
    assert "never by a person's name" in CUES_LINE


def test_p12_a_cue_in_another_language_than_its_fact_is_dropped(
    client: TestClient, app: FastAPI, fake_openai: FakeOpenAIServer
) -> None:
    """Another script, or a language the detector tells apart, drops the cue
    alone; a lone noun it cannot place stays (when we cannot tell, we keep)."""
    cues = ["plombier", "to the plumber", "водопроводчик", "gel des tuyaux", "pipes"]
    fake_openai.script(chat=[reply(fact(cues=cues))])
    ingest(client, app, SAID)
    assert stored_cues(app.state.store) == ["plombier\ngel des tuyaux\npipes"]


def test_p12_cues_are_asked_in_the_target_language_the_prompt_names(
    tmp_path: Path, fake_openai: FakeOpenAIServer, clock: FakeClock
) -> None:
    application = make_app(
        tmp_path, fake_openai, clock, cues=True, language_overrides=((SCOPE, "fr"),)
    )
    try:
        with TestClient(application, headers=auth("all")) as forced:
            fake_openai.script(chat=[reply(fact(cues=["plombier"]))])
            ingest(forced, application, SAID)
        system = fake_openai.chat_calls[0].messages[0]["content"]
        named = system.index("TARGET LANGUAGE: write every statement, value and summary in French")
        assert system.index(cues_line([], "fr")) > named
        assert "Write them in French, the target language above" in cues_line([], "fr")
    finally:
        application.state.store.close()


def test_p12_the_cues_line_never_forbids_english_to_an_english_target() -> None:
    english = cues_line(["en"], None)
    assert "Write them in English" in english and "not even" not in english
    assert "not even into English" in cues_line(["fr"], None)
    assert "not even into English" in cues_line(["en"], "fr")  # the scope's language wins
    mixed = cues_line(["fr", "ar"], None)
    assert "in the language of its statement" in mixed and "English" not in mixed


def test_p12_cues_are_judged_against_the_language_asked_not_the_statement(
    tmp_path: Path, fake_openai: FakeOpenAIServer, clock: FakeClock
) -> None:
    """The scope forces French and the model wrote the statement in English
    anyway (flagged): the French cues it was asked for stay, an English one goes."""
    application = make_app(
        tmp_path, fake_openai, clock, cues=True, language_overrides=((SCOPE, "fr"),)
    )
    english = "Lucas always turns off the chalet's water before he leaves."
    try:
        with TestClient(application, headers=auth("all")) as forced:
            fake_openai.script(
                chat=[
                    reply(fact(statement=english, cues=["chez le plombier", "to the plumber"])),
                    reply(fact(statement=english, cues=["chez le plombier", "to the plumber"])),
                ]
            )
            ingest(forced, application, SAID)
            store: Store = application.state.store
            (row,) = store.execute("SELECT flags, cues FROM facts").fetchall()
            assert "language_mismatch" in row["flags"]
            assert row["cues"] == "chez le plombier"
    finally:
        application.state.store.close()
