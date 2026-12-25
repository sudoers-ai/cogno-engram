"""``relations_grouping``: one line per (relation, name, type, direction, side), with a count.

``label_key`` is pinned over EVERY code point and never over a hand-picked list: a second fold that
drifts from the store's agrees on almost everything somebody would think of writing down.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from cogno_engram.folding import fold_label
from cogno_engram.relations_grouping import group_edges, label_key


def _every_code_point() -> "list[str]":
    return [chr(cp) for cp in range(sys.maxunicode + 1) if not 0xD800 <= cp <= 0xDFFF]


def _expected(text: str) -> str:
    return " ".join(fold_label(text).split())


def _row(other="Ana Prado", relation="KNOWS", other_type="PERSON", confidence=0.9, **more):
    return {"relation": relation, "other": other, "other_type": other_type,
            "confidence": confidence, **more}


# ── the key ──────────────────────────────────────────────────────────────────────────────

def test_the_key_is_the_stores_own_fold_on_every_code_point():
    wrong = [c for c in _every_code_point() if label_key(c) != _expected(c)]
    assert wrong == [], (f"{len(wrong)} code points key differently from the store, e.g. "
                         f"{[hex(ord(c)) for c in wrong[:10]]}")


def test_the_key_is_the_stores_own_fold_inside_a_name():
    """The same between letters and under a combining accent: a fold that agreed on the lone
    character and not in context would still split one node in two."""
    wrong = [c for c in _every_code_point()[::7]
             if label_key(f"Ana{c}́ Luz") != _expected(f"Ana{c}́ Luz")]
    assert wrong == [], f"{len(wrong)} code points, e.g. {[hex(ord(c)) for c in wrong[:10]]}"


def test_without_whitespace_the_key_is_exactly_the_stores():
    """The departure is whitespace and nothing else."""
    for c in _every_code_point():
        if c.isspace() or any(ch.isspace() for ch in fold_label(c)):
            continue
        assert label_key(c) == fold_label(c), hex(ord(c))


def test_the_two_directions_a_second_fold_gets_wrong():
    assert label_key("Bjørn") == label_key("Bjorn")          # one node: the store transliterates
    assert label_key("𝐋𝐢𝐧𝐚") != label_key("lina")            # two nodes: it keeps these letters apart


def test_the_declared_extras_are_whitespace_and_none():
    assert label_key("  Lívia   Antônia ") == "livia antonia"
    assert label_key(None) == ""


# ── the lines ────────────────────────────────────────────────────────────────────────────

def test_spellings_of_one_name_are_one_line_shown_as_the_graph_most_often_writes_it():
    [group] = group_edges([_row("LIVIA  PRADO"), _row("Lívia Prado"), _row("Lívia Prado")])
    [line] = group.others
    assert (line.other, line.count) == ("Lívia Prado", 3)


def test_on_a_tie_the_smallest_spelling_wins_whatever_order_the_rows_came_in():
    rows = [_row("Lívia"), _row("LIVIA")]
    assert group_edges(rows)[0].others[0].other == "LIVIA"
    assert group_edges(rows[::-1])[0].others[0].other == "LIVIA"


def test_the_confidence_of_a_line_is_its_strongest_edge():
    for order in ((0.4, 0.9, 0.6), (0.9, 0.4, 0.6)):
        [group] = group_edges([_row(confidence=c) for c in order])
        assert group.others[0].confidence == 0.9


@pytest.mark.parametrize("bad", ["high", object(), None], ids=["text", "bare-object", "none"])
def test_a_confidence_that_is_no_number_counts_as_none_at_all(bad):
    assert group_edges([_row(confidence=bad)])[0].others[0].confidence == 0.0


def test_opposite_directions_are_two_facts_and_two_lines():
    [group] = group_edges([_row(direction="out"), _row(direction=" IN "), _row(direction="both")])
    assert [line.direction for line in group.others] == ["out", "in", ""]


def test_two_labels_and_two_types_are_never_one_line():
    [group] = group_edges([_row("Lina"), _row("Lina Barros"), _row("Lina", other_type="ORG")])
    assert len(group.others) == 3


def test_the_relation_is_compared_exactly():
    groups = group_edges([_row(relation="INTEGRATES_WITH"), _row(relation=" INTEGRATE_WITH "),
                          _row(relation="INTEGRATES_WITH")])
    assert [(g.relation, g.count) for g in groups] == [("INTEGRATES_WITH", 2), ("INTEGRATE_WITH", 1)]


def test_the_persons_own_node_is_one_side_under_any_label_and_another_node_is_its_own():
    own = group_edges([_row(self="Rui", self_is_contact=True), _row(self="Rui Melo", self_is_contact=True)])
    assert [(o.self_label, o.self_is_contact, o.count) for o in own[0].others] == [("Rui", True, 2)]
    others = group_edges([_row(self="Teacher A", self_is_contact=False),
                          _row(self="Teacher B", self_is_contact=False)])
    assert [o.self_label for o in others[0].others] == ["Teacher A", "Teacher B"]


def test_a_side_the_row_did_not_say_is_never_asserted():
    assert group_edges([_row(self_is_contact="yes")])[0].others[0].self_is_contact is None


def test_objects_are_read_like_mappings_and_a_row_that_names_nobody_is_skipped():
    row = SimpleNamespace(relation="KNOWS", other="Ana", other_type="PERSON", confidence=0.876,
                          self_label="Rui", self_is_contact=True, direction="out")
    [group] = group_edges([row, _row("  "), _row(None)])
    assert group.count == 1
    assert group.others[0].to_dict() == {
        "other": "Ana", "other_type": "PERSON", "direction": "out", "self": "Rui",
        "self_is_contact": True, "confidence": 0.88, "count": 1}


def test_order_is_first_appearance_and_nothing_gives_nothing():
    groups = group_edges([_row("Zeca", "B"), _row("Ana", "A"), _row("Bia", "B")])
    assert [(g.relation, [o.other for o in g.others]) for g in groups] == [("B", ["Zeca", "Bia"]),
                                                                          ("A", ["Ana"])]
    assert group_edges([]) == [] and group_edges(None) == []
