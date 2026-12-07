"""The released per-episode results reproduce the numbers reported in the paper."""
import pytest

from bayes_recovery import reporting

PAPER_TABLE2 = {"base_llm": (20.6, 37.6, 38.3), "fixed_retry_3": (37.3, 39.0, 32.5),
                "fixed_retry_2": (37.9, 38.6, 34.0), "self_reflection": (22.4, 33.7, 28.6),
                "btm": (46.4, 38.4, 37.5), "bayes_recovery": (47.1, 40.0, 42.7)}
PAPER_FIG3 = {"T": (46, 19, -30), "P": (-38, -2, 85)}
PAPER_TABLE3 = {"prior_only": (-17.2, -16.2, 0.1), "first_error_only": (-17.2, -16.2, -0.2),
                "no_recovery_transition": (-5.6, -1.7, 0.4), "no_group_budget": (0.0, -0.4, -0.4)}
PAPER_TABLE4 = {"completion_smoothing": ([46, 48, 49], [48, 48, 47], [60, 60, 60]),
                "history_length": ([43, 47, 48], [43, 47, 48], [60, 60, 60]),
                "recovery_smoothing": ([48, 48, 48], [48, 48, 48], [60, 60, 60])}
MODELS = tuple(reporting.MODELS)


@pytest.fixture(scope="module")
def episodes():
    return reporting.load_episodes("results")


def test_every_method_has_1044_runs(episodes):
    for rows in episodes.values():
        for method in (*PAPER_TABLE2, *PAPER_TABLE3):
            assert reporting.successes(rows, method)[1] == 1044


def test_table2(episodes):
    table = reporting.main_table(episodes)
    for method, expected in PAPER_TABLE2.items():
        assert tuple(round(table[method][m], 1) for m in MODELS) == expected


def test_fig3(episodes):
    difference = reporting.fault_type_difference(episodes)
    for state, expected in PAPER_FIG3.items():
        assert tuple(difference[m][state] for m in MODELS) == expected


def test_table3(episodes):
    table = reporting.ablation_table(episodes)
    for variant, expected in PAPER_TABLE3.items():
        assert tuple(round(table[variant][m], 1) + 0.0 for m in MODELS) == expected


def test_table4():
    table = reporting.sweep_table(reporting.load_sweep("results"))
    for name, expected in PAPER_TABLE4.items():
        assert tuple(table[name][m] for m in MODELS) == expected
