"""A question's function words do not make a fact a lexical match: fifty
short French facts, one close in meaning to the question and sharing no word
with it, the others sharing only function words with it. The dense side finds
the close fact; the fusion keeps it first."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from iifa.api.app import create_app
from tests.conftest import FakeClock
from tests.fakes.openai_server import FakeOpenAIServer
from tests.helpers import auth, remember
from tests.model.test_tier3 import tier3_settings
from tests.tier2 import SCOPE, run_all

CLOSE = "Couper l'arrivée d'eau du chalet à chaque départ."
SENTENCE = "La maison en montagne est vide tout l'hiver. Est-ce que le gel n'est pas une menace ?"
# the second leans French by its accent alone; the third is one word
QUESTIONS = (SENTENCE, "procédure fermeture en hiver", "hivernage")
NEAR = [1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

# every one shares function words of the sentence ("le", "est", "une", "que",
# "pas", "en") and no other word with any question
TEMPLATES = (
    "Le reçu numéro {i} est rangé en haut de l'armoire.",
    "Une facture {i} que Paul attend n'est pas réglée.",
    "Le vélo {i} est garé en bas de l'immeuble.",
    "Une boîte {i} que Léa a peinte est sur l'étagère.",
    "Le carnet {i} est pas loin de la fenêtre.",
    "Une lampe {i} que Nora a choisie est en cuivre.",
    "Le gâteau {i} est prévu pour l'anniversaire de Sami.",
)


def distractors() -> list[str]:
    return [TEMPLATES[i % len(TEMPLATES)].format(i=i + 1) for i in range(49)]


def far(i: int) -> list[float]:
    """Orthogonal to NEAR: every distractor is far from every question."""
    vector = [0.0] * 8
    vector[2 + i % 6] = 1.0
    vector[2 + (i + 1) % 6] = 0.1 * (i % 5)
    return vector


@pytest.fixture
def app(tmp_path: Path, fake_openai: FakeOpenAIServer, clock: FakeClock) -> Iterator[FastAPI]:
    application = create_app(tier3_settings(tmp_path, fake_openai), clock=clock)
    yield application
    application.state.store.close()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app, headers=auth("all")) as test_client:
        yield test_client


def stored(client: TestClient, app: FastAPI, fake: FakeOpenAIServer) -> str:
    others = distractors()
    fake.set_vectors(
        {
            CLOSE: NEAR,
            **{q: NEAR for q in QUESTIONS},
            **{text: far(i) for i, text in enumerate(others)},
        }
    )
    close: str = remember(client, CLOSE)["fact"]["id"]
    for text in others:
        remember(client, text)
    run_all(client, app)
    return close


def recall(client: TestClient, query: str, budget: int) -> dict[str, Any]:
    body = {"scope": SCOPE, "query": query, "budget_tokens": budget}
    response = client.post("/v1/recall", json=body)
    assert response.status_code == 200, response.text
    result: dict[str, Any] = response.json()
    assert result["tier"] == 3 and result["dense"] == "on"
    return result


@pytest.mark.parametrize("query", QUESTIONS)
@pytest.mark.parametrize("budget", [800, 4000])
def test_a_close_fact_comes_first_whatever_function_words_the_question_holds(
    client: TestClient, app: FastAPI, fake_openai: FakeOpenAIServer, query: str, budget: int
) -> None:
    close = stored(client, app, fake_openai)
    items = recall(client, query, budget)["items"]
    assert items[0]["id"] == close, [i["why"] for i in items[:3]]
    assert all("query term" not in i["why"] for i in items)


def test_a_function_word_is_never_shown_as_why_a_fact_matched(
    client: TestClient, app: FastAPI, fake_openai: FakeOpenAIServer
) -> None:
    stored(client, app, fake_openai)
    whys = [i["why"] for i in recall(client, SENTENCE, 4000)["items"]]
    for word in ("le", "est", "une", "que", "pas", "en"):
        assert all(f"'{word}'" not in why for why in whys)
