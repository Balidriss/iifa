"""forget_scope: everything a scope and the scopes below it hold, in one call."""

from __future__ import annotations

import pytest

from iifa.dream.journal import Journal
from iifa.dream.policy import ReviewPolicy
from iifa.dream.run import DREAM_JOB
from iifa.ingest import queue as queue_module
from iifa.ingest import sessions
from iifa.ingest.queue import Queue
from iifa.ingest.worker import EMBED_KIND
from iifa.scopes import ScopeError, Visibility
from iifa.store import repo
from iifa.store.models import Fact, Node, Source
from iifa.store.repo import SCOPE_COUNTS, NotFound, ScopeBusy, Store

ALICE = "user:alice"
CODE = "user:alice/mode:code"
CHAT = "user:alice/mode:chat"
BOB = "user:bob"


def _fill(store: Store, scope: str, word: str) -> tuple[Node, Source, Fact]:
    node = store.create_node(scopes=[scope], name=f"{word} node")
    source = store.add_source(scopes=[scope], kind="turn", text=f"{word} source")
    fact = store.add_fact(
        scopes=[scope],
        node_id=node.id,
        statement=f"{word} fact",
        origin="extracted",
        source_id=source.id,
    )
    return node, source, fact


def _counts(**given: int) -> dict[str, int]:
    return {**dict.fromkeys(SCOPE_COUNTS, 0), **given}


def _scope_rows(store: Store, scope: str) -> int:
    return int(
        store.execute("SELECT count(*) FROM record_scopes WHERE scope = ?", (scope,)).fetchone()[0]
    ) + int(
        store.execute("SELECT count(*) FROM lex_scope_stats WHERE scope = ?", (scope,)).fetchone()[
            0
        ]
    )


def test_forget_scope_empties_the_scope_and_what_is_below_it_only(store: Store) -> None:
    alice = _fill(store, ALICE, "alpha")
    code = _fill(store, CODE, "bravo")
    below = _fill(store, CODE + "/task:one", "charlie")
    chat = _fill(store, CHAT, "delta")
    bob = _fill(store, BOB, "echo")
    # a name that only starts like the scope, and one a LIKE wildcard would match
    near = _fill(store, "user:alice/mode:coder", "foxtrot")
    wild = _fill(store, "user:alice/mode:c_de", "golf")

    assert store.forget_scope(CODE) == _counts(nodes=2, facts=2, sources=2)

    for gone in (*code, *below):
        with pytest.raises(NotFound):
            store.scopes_of(gone.id)
    for kept in (*alice, *chat, *bob, *near, *wild):
        assert store.scopes_of(kept.id)
    assert _scope_rows(store, CODE) == 0 and _scope_rows(store, CODE + "/task:one") == 0
    assert store.postings(["bravo"], Visibility.of_subtree(ALICE)) == []
    assert store.postings(["delta"], Visibility.of_subtree(ALICE)) != []

    # the wildcard scope is emptied alone: its `_` matches no other name
    assert store.forget_scope("user:alice/mode:c_de") == _counts(nodes=1, facts=1, sources=1)
    assert store.scopes_of(near[0].id)

    assert store.forget_scope(ALICE) == _counts(nodes=3, facts=3, sources=3)
    counts = store.counts()
    assert (counts["nodes"], counts["facts"], counts["sources"]) == (1, 1, 1)
    assert store.get_fact(bob[2].id).statement == "echo fact"
    # an empty scope is emptied again without a word
    assert store.forget_scope(ALICE) == _counts()


def test_forget_scope_dry_run_counts_and_changes_nothing(store: Store) -> None:
    _fill(store, CODE, "bravo")
    _fill(store, CHAT, "delta")
    before = store.counts()

    preview = store.forget_scope(ALICE, dry_run=True)

    assert preview == _counts(nodes=2, facts=2, sources=2)
    assert store.counts() == before
    assert store.postings(["bravo"], Visibility.of_scope(CODE)) != []
    assert store.forget_scope(ALICE) == preview
    assert store.counts()["nodes"] == 0


def test_forget_scope_takes_a_record_shared_with_another_scope_and_says_so(store: Store) -> None:
    code_node = store.create_node(scopes=[CODE], name="Bravo")
    chat_node = store.create_node(scopes=[CHAT], name="Delta")
    shared = store.add_fact(scopes=[CODE, CHAT], statement="in both", origin="explicit")
    edge = store.add_edge(
        scopes=[CHAT], src=code_node.id, dst=chat_node.id, type="knows", origin="explicit"
    )

    removed = store.forget_scope(CODE)

    assert removed == _counts(nodes=1, facts=1, edges=1, shared=1)
    with pytest.raises(NotFound):
        store.get_fact(shared.id)
    with pytest.raises(NotFound):
        store.get_edge(edge.id)  # an edge goes with either of its ends
    assert store.get_node(chat_node.id).name == "Delta"


def test_forget_scope_takes_an_edge_and_a_source_of_its_own_between_outside_records(
    store: Store,
) -> None:
    a = store.create_node(scopes=[CHAT], name="Delta")
    b = store.create_node(scopes=[CHAT], name="Echo")
    edge = store.add_edge(scopes=[CODE], src=a.id, dst=b.id, type="knows", origin="explicit")
    bare = store.add_source(scopes=[CODE], kind="turn", text="said in code, no fact")
    source = store.add_source(scopes=[CODE], kind="turn", text="said in code")
    grounded = store.add_fact(
        scopes=[CHAT],
        node_id=a.id,
        statement="kept in chat",
        origin="extracted",
        source_id=source.id,
    )

    removed = store.forget_scope(CODE)

    # a source takes the facts grounded in it, as `forget` of that source does
    assert removed == _counts(edges=1, sources=2, facts=1)
    for gone in (edge.id, bare.id, source.id, grounded.id):
        with pytest.raises(NotFound):
            store.scopes_of(gone)
    assert store.get_node(a.id).name == "Delta" and store.get_node(b.id).name == "Echo"


def test_forget_scope_takes_what_is_kept_per_scope(store: Store) -> None:
    queue, journal = Queue(store), Journal(store)
    kept_ids: dict[str, str] = {}
    for scope, word in ((CODE, "bravo"), (CHAT, "delta")):
        _node, source, fact = _fill(store, scope, word)
        queue.enqueue("turn", {"user": f"{word} waiting"}, scopes=[scope])
        failed = queue.enqueue("turn", {"user": f"{word} failed"}, scopes=[scope])
        state = sessions.SessionState(key=f"session-{word}", scopes=(scope,))
        sessions.save(
            store,
            state,
            frame=f"{word} frame",
            frame_episode=False,
            ended=False,
            facts=[],
            trace=(source.id, f"{word} words"),
        )
        created = store.create_probe_set(
            scope=scope, name=word, budget_tokens=100, probes=[(f"{word}?", [fact.id])]
        )
        run = journal.create_run(
            scope=scope, dry_run=False, operations=None, budget={}, policy=ReviewPolicy.default()
        )
        journal.set_cursor(scope, "node_" + "0" * 26)
        kept_ids[scope] = created.id
        kept_ids[scope + "/run"] = run.id
        kept_ids[scope + "/failed"] = failed.id
    for scope in (CODE, CHAT):  # a failed job keeps its words
        store.execute(
            "UPDATE queue SET status = 'failed' WHERE id = ?", (kept_ids[scope + "/failed"],)
        )

    removed = store.forget_scope(CODE)

    assert removed == _counts(
        nodes=1,
        facts=1,
        sources=1,
        probes_deleted=1,
        probe_sets=1,
        sessions=1,
        session_turns=1,
        jobs=2,
        dream_runs=1,
    )
    assert [job.scopes for job in queue.jobs()] == [(CHAT,), (CHAT,)]
    assert store.execute("SELECT count(*) FROM sessions").fetchone()[0] == 1
    assert sessions.load(store, "session-delta", [CHAT]).frame == "delta frame"
    with pytest.raises(NotFound):
        store.get_probe_set(kept_ids[CODE])
    assert store.get_probe_set(kept_ids[CHAT]).name == "delta"
    with pytest.raises(NotFound):
        journal.get_run(kept_ids[CODE + "/run"])
    assert journal.get_run(kept_ids[CHAT + "/run"]).scope == CHAT
    assert journal.cursor(CODE) == "" and journal.cursor(CHAT) != ""


def test_forget_scope_is_refused_while_a_job_of_the_scope_runs(store: Store) -> None:
    queue = Queue(store)
    _fill(store, CODE, "bravo")
    _fill(store, CHAT, "delta")
    queue.enqueue("turn", {"user": "bravo running"}, scopes=[CODE])
    running = queue.claim()
    assert running is not None
    before = store.counts()

    for dry_run in (True, False):
        with pytest.raises(ScopeBusy):
            store.forget_scope(ALICE, dry_run=dry_run)
        with pytest.raises(ScopeBusy):
            store.forget_scope(CODE, dry_run=dry_run)
    assert store.counts() == before
    # a job of another scope stops nothing
    assert store.forget_scope(CHAT)["nodes"] == 1

    queue.complete(running.id)
    assert store.forget_scope(CODE)["nodes"] == 1


def test_forget_scope_takes_a_scope_by_its_exact_name_whatever_the_case(store: Store) -> None:
    """``user:Alice`` is another owner than ``user:alice``: its records, its
    probe sets, its dream runs and its waiting turns stay."""
    queue, journal = Queue(store), Journal(store)
    mine = _fill(store, CODE, "bravo")
    kept: list[str] = []
    for other in ("user:Alice/mode:code", "USER:ALICE/mode:code", "user:aLICE/x:y"):
        _node, _source, fact = _fill(store, other, "hotel")
        kept.append(fact.id)
        queue.enqueue("turn", {"user": "waiting"}, scopes=[other])
        store.create_probe_set(
            scope=other, name="set", budget_tokens=100, probes=[("hotel?", [fact.id])]
        )
        journal.create_run(
            scope=other, dry_run=False, operations=None, budget={}, policy=ReviewPolicy.default()
        )
        journal.set_cursor(other, "node_" + "0" * 26)
    before = store.counts()

    assert store.forget_scope(ALICE) == _counts(nodes=1, facts=1, sources=1)

    with pytest.raises(NotFound):
        store.scopes_of(mine[0].id)
    for fact_id in kept:
        assert store.get_fact(fact_id).statement == "hotel fact"
    after = store.counts()
    assert (after["nodes"], after["queue"]) == (before["nodes"] - 1, before["queue"])
    for table in ("probe_sets", "dream_runs", "dream_cursors"):
        assert store.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 3, table


def test_forget_scope_leaves_another_scopes_session_that_names_a_forgotten_node(
    store: Store,
) -> None:
    """Forgetting one node sweeps every session for its name. Emptying a
    scope does not: its own sessions are gone, and what another scope's
    session says is that scope's words."""
    store.create_node(scopes=[CODE], name="Paris")
    source = store.add_source(scopes=[BOB], kind="turn", text="I am moving to Paris next year")
    sessions.save(
        store,
        sessions.SessionState(key="bob", scopes=(BOB,)),
        frame=None,
        frame_episode=False,
        ended=False,
        facts=[],
        trace=(source.id, "I am moving to Paris next year"),
    )

    assert store.forget_scope(CODE) == _counts(nodes=1)

    assert [t.excerpt for t in sessions.load(store, "bob", [BOB]).turns] == [
        "I am moving to Paris next year"
    ]


def test_forget_scope_waits_for_a_dream_running_above_and_leaves_the_embed_job(
    store: Store,
) -> None:
    queue = Queue(store)
    _fill(store, CODE, "bravo")

    # the store's embed job carries the scope of the write that asked for it
    def put(kind: str, scope: str, status: str) -> str:
        job = queue.enqueue(kind, {}, scopes=[scope])
        store.execute("UPDATE queue SET status = ? WHERE id = ?", (status, job.id))
        return job.id

    running_embed = put("embed", CODE, "running")
    waiting_embed = put("embed", CODE, "pending")
    done_turn = put("turn", CODE, "done")
    done_embed = put("embed", CODE, "done")
    other_done = put("embed", CHAT, "done")
    assert store.forget_scope(CODE, dry_run=True)["nodes"] == 1  # an embed job stops nothing

    # a dream of the owner's root reads the subtree it is asked to empty
    dream = put("dream", ALICE, "running")
    for dry_run in (True, False):
        with pytest.raises(ScopeBusy):
            store.forget_scope(CODE, dry_run=dry_run)
    store.execute("UPDATE queue SET status = 'done' WHERE id = ?", (dream,))
    # a turn running above writes nothing below, and a dream beside reads nothing here
    put("turn", ALICE, "running")
    put("dream", CHAT, "running")

    removed = store.forget_scope(CODE)

    assert (removed["nodes"], removed["jobs"]) == (1, 0)  # a done row is not a waiting turn
    left = {job.id for job in queue.jobs()}
    assert {running_embed, waiting_embed} <= left  # the store's backlog is not stalled
    assert not {done_turn, done_embed} & left  # no finished row names the scope
    assert other_done in left  # another scope's finished row is not this one's


def test_the_store_names_the_queues_words_as_the_queue_does() -> None:
    assert repo._JOB_RUNNING == queue_module.RUNNING
    assert repo._JOBS_WAITING == (queue_module.PENDING, queue_module.FAILED)
    assert (repo._JOB_EMBED, repo._JOB_DREAM) == (EMBED_KIND, DREAM_JOB)


def test_forget_scope_refuses_a_malformed_scope(store: Store) -> None:
    for bad in ("*", "", "alice", "user:alice/"):
        with pytest.raises(ScopeError):
            store.forget_scope(bad)
