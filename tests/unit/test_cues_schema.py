"""A fact's cues through the closed schema: a bad cue is dropped, never
its fact."""

from __future__ import annotations

from typing import Any

import pytest

from iifa.ingest.schema import CUE_CHARS, CUE_COUNT, ProposedFact


def parsed(cues: Any) -> list[str]:
    return ProposedFact.model_validate({"statement": "Lucas ferme le chalet.", "cues": cues}).cues


def test_cues_are_kept_flat_and_in_order() -> None:
    assert parsed(["plombier", "  gel\ndes tuyaux "]) == ["plombier", "gel des tuyaux"]


def test_no_cues_is_an_empty_list() -> None:
    assert ProposedFact.model_validate({"statement": "Lucas ferme le chalet."}).cues == []


@pytest.mark.parametrize("cues", ["plombier", 3, {"a": "b"}, None])
def test_cues_that_are_not_a_list_are_no_cues(cues: Any) -> None:
    assert parsed(cues) == []


def test_a_cue_that_is_not_short_text_is_dropped_alone() -> None:
    long = "x" * (CUE_CHARS + 1)
    assert parsed(["plombier", long, 7, "", "   ", None, "gel"]) == ["plombier", "gel"]


def test_a_cue_of_the_bound_is_kept() -> None:
    assert parsed(["x" * CUE_CHARS]) == ["x" * CUE_CHARS]


def test_cues_past_the_bound_are_dropped() -> None:
    many = [f"cue {i}" for i in range(CUE_COUNT + 3)]
    assert parsed(many) == many[:CUE_COUNT]


def test_a_cue_said_twice_is_kept_once() -> None:
    assert parsed(["plombier", "Plombier", "gel"]) == ["plombier", "gel"]
