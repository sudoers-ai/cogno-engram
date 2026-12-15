from cogno_engram import hypnos
from cogno_engram.types import TurnRecord


def _turn(**kw):
    base = dict(session_id="sess", scope="s", turn_n=1, user_input="x")
    base.update(kw)
    return TurnRecord(**base)


def test_goal_new_emits_started_memory():
    mems = hypnos.micro_consolidate(_turn(goal="agendamento", goal_status="NEW"))
    assert len(mems) == 1
    assert mems[0].category == "goal" and mems[0].content == "Started goal: agendamento"
    assert mems[0].confidence == 0.9


def test_goal_completed_is_absolute_confidence():
    mems = hypnos.micro_consolidate(_turn(goal="agendamento", goal_status="COMPLETED"))
    assert mems[0].content == "Completed goal: agendamento" and mems[0].confidence == 1.0


def test_goal_unchanged_emits_nothing():
    prev = _turn(goal="g", goal_status="ONGOING")
    cur = _turn(goal="g", goal_status="ONGOING")
    assert hypnos.micro_consolidate(cur, prev) == []


def test_frustration_is_edge_triggered():
    prev = _turn(sentiment="NEUTRAL")
    cur = _turn(sentiment="FRUSTRATED")
    mems = hypnos.micro_consolidate(cur, prev)
    assert any(m.category == "sentiment" for m in mems)
    # already frustrated → not re-emitted
    assert hypnos.micro_consolidate(_turn(sentiment="FRUSTRATED"),
                                    _turn(sentiment="FRUSTRATED")) == []


def test_pii_leak_recorded_as_fact_not_value():
    mems = hypnos.micro_consolidate(_turn(pii_types=["EMAIL", "PHONE"]))
    pii = [m for m in mems if m.category == "pii"]
    assert pii and pii[0].confidence == 1.0 and "EMAIL" in pii[0].content


def test_new_domain_becomes_preference():
    prev = _turn(domains=["FINANCE"])
    cur = _turn(domains=["FINANCE", "HEALTH"])
    mems = hypnos.micro_consolidate(cur, prev)
    prefs = [m for m in mems if m.category == "preference"]
    assert [m.content for m in prefs] == ["Interested in domain: HEALTH"]


# ── ABANDONED: the abandoned name comes from the PREVIOUS turn, never this one ──
# On an ABANDONED turn the router has already moved `turn.goal` to the NEW objective,
# so naming the abandonment from `turn.goal` records "abandoned <the thing just asked
# for>". The abandoned goal is `prev.goal`.

def test_abandoned_names_the_previous_goal_not_the_new_one():
    # "marca uma consulta" (scheduling) then "me manda o boleto" (billing): the second
    # turn abandons scheduling and its `goal` is already the new billing objective.
    prev = _turn(goal="agendar consulta", goal_status="ONGOING")
    cur = _turn(goal="enviar boleto", goal_status="ABANDONED")
    mems = hypnos.micro_consolidate(cur, prev)
    abandoned = [m for m in mems if m.content.startswith("Abandoned goal:")]
    assert [m.content for m in abandoned] == ["Abandoned goal: agendar consulta"]
    assert abandoned[0].confidence == 0.85
    # The new objective is NOT recorded as started here: today's rule emits "Started
    # goal" only for goal_status == NEW, and an ABANDONED turn is not that.
    assert not any(m.content.startswith("Started goal:") for m in mems)


def test_abandoned_without_known_previous_turn_writes_nothing():
    # First turn of a conversation (or any turn the host could not pair with a prev):
    # the abandoned goal is not a fact we hold, so no abandonment memory is written.
    mems = hypnos.micro_consolidate(_turn(goal="enviar boleto", goal_status="ABANDONED"))
    assert not any(m.content.startswith("Abandoned goal:") for m in mems)


def test_abandoned_with_blank_previous_goal_writes_nothing():
    prev = _turn(goal="", goal_status="ONGOING")
    cur = _turn(goal="enviar boleto", goal_status="ABANDONED")
    mems = hypnos.micro_consolidate(cur, prev)
    assert not any(m.content.startswith("Abandoned goal:") for m in mems)


def test_abandoned_when_previous_goal_equals_new_writes_nothing():
    # Nothing was really left behind — the names match, so there is no abandonment to record.
    prev = _turn(goal="enviar boleto", goal_status="ONGOING")
    cur = _turn(goal="enviar boleto", goal_status="ABANDONED")
    mems = hypnos.micro_consolidate(cur, prev)
    assert not any(m.content.startswith("Abandoned goal:") for m in mems)


def test_two_abandonments_in_a_row_each_name_their_own_previous_goal():
    # A → B (abandon A), then B → C (abandon B).
    first = hypnos.micro_consolidate(
        _turn(goal="B", goal_status="ABANDONED"),
        _turn(goal="A", goal_status="ONGOING"))
    second = hypnos.micro_consolidate(
        _turn(goal="C", goal_status="ABANDONED"),
        _turn(goal="B", goal_status="ABANDONED"))
    assert [m.content for m in first if m.content.startswith("Abandoned goal:")] \
        == ["Abandoned goal: A"]
    assert [m.content for m in second if m.content.startswith("Abandoned goal:")] \
        == ["Abandoned goal: B"]


def test_abandoned_carries_the_turns_voice():
    prev = _turn(goal="agendar consulta", goal_status="ONGOING", voiced_by="closer")
    cur = _turn(goal="enviar boleto", goal_status="ABANDONED", voiced_by="closer")
    mems = hypnos.micro_consolidate(cur, prev)
    abandoned = [m for m in mems if m.content.startswith("Abandoned goal:")]
    assert abandoned and abandoned[0].first_heard_by == "closer"
