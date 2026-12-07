import pytest

from bayes_recovery.completion_rates import BranchPair, CompletionTable, DecisionContext, budget_bin


def test_budget_bins():
    assert [budget_bin(r) for r in (1, 5, 6, 10, 11, 15, 16, 19)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_hierarchical_smoothing():
    pairs = [BranchPair("T", 1, 3, True, False)] * 3 + [BranchPair("T", 1, 2, False, True)] + \
            [BranchPair("P", 0, 3, False, True)] * 2
    table = CompletionTable.from_pairs(pairs)
    assert table.num_pairs() == 6
    assert table.counts["T/1/3"] == {"n": 3, "retry": 3, "alternative": 0}
    context = DecisionContext(tool_group=1, remaining_calls=17, budget_bin=3)
    state = (3 + 1) / (4 + 2)                              # mu_{T,retry}
    group = (3 + 16 * state) / (4 + 16)                    # mu_{T,retry,g=1}
    cell = (3 + 16 * group) / (3 + 16)                     # mu_{T,retry,g=1,r=3}
    assert table.rate("T", "retry", context) == pytest.approx(cell)
    assert table.rate("T", "retry", context, conditional=False) == pytest.approx(state)
    # An empty table gives the Beta(1, 1) prior mean everywhere.
    assert CompletionTable().rate("P", "alternative", context) == pytest.approx(0.5)


def test_serialization_round_trip():
    table = CompletionTable.from_pairs([BranchPair("P", 0, 1, True, True)])
    assert CompletionTable.from_dict(table.to_dict()).counts == table.counts
