import pytest

from synapse_backend.ctxdebug.evaluate import rank_of, spearman, top1
from synapse_backend.ctxdebug.common import classify
from synapse_backend.ctxdebug.report import wilson
from synapse_backend.ctxdebug.tasks import FAMILIES, Turn, build_case


def test_spearman_known_values():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 1], [1, 2, 3]) == 0.0  # no variation, no correlation


def test_top1_shares_credit_across_ties():
    assert top1([0.1, 0.9, 0.2], [1, 5, 2]) == 1.0
    assert top1([0.1, 0.9, 0.2], [5, 1, 2]) == 0.0
    assert top1([0.9, 0.9, 0.2], [5, 1, 2]) == 0.5  # two tied for first, one of them is right
    assert rank_of([3, 1, 2], 1) == 3


def test_classify_whole_word_and_first_line_only():
    assert classify("Maple Street", "Maple Street", "Cedar Avenue") == "old"
    assert classify("cedar avenue.", "Maple Street", "Cedar Avenue") == "new"
    assert classify("Pizza", "Pizza", "Pizzas") == "old"  # whole-word match: Pizzas is not Pizza
    assert classify("Maple Street or Cedar Avenue", "Maple Street", "Cedar Avenue") == "other"
    assert classify("Okay.\nMaple Street", "Maple Street", "Cedar Avenue") == "other"
    assert classify("", "a", "b") == "other"


def test_wilson_interval_is_sensible():
    p, lo, hi = wilson(5, 10)
    assert p == 0.5 and lo < 0.5 < hi and 0.2 < lo and hi < 0.8
    assert wilson(0, 0) is None
    assert wilson(10, 10)[2] <= 1.0


def test_delete_turns_keeps_alternation_and_the_question():
    from synapse_backend.ctxdebug.common import delete_turns

    case = build_case(FAMILIES[0], 4, 41)
    turns = list(case.turns)
    for removal in ([0], [1], [len(turns) - 2], [len(turns) - 1], list(range(len(turns)))):
        result = delete_turns(turns, removal)
        assert result[-1] == turns[-1]
        roles = [t.role for t in result]
        assert roles[0] == "user" or len(result) == 1
        assert all(a != b for a, b in zip(roles, roles[1:]))


def test_top_turns_enumerates_ties():
    from synapse_backend.ctxdebug.common import top_turns

    assert top_turns([3, 1, 2], 1) == [(0,)]
    assert top_turns([1, 1, 1], 1) == [(0,), (1,), (2,)]
    assert top_turns([5, 2, 2], 2) == [(0, 1), (0, 2)]
