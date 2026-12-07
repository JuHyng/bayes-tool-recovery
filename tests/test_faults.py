from bayes_recovery.faults import FaultInjector
from bayes_recovery.tool_status import error_category, tool_group


def first_tool_of_group(group):
    return next(f"tool_{i}" for i in range(100) if tool_group(f"tool_{i}") == group)


def test_first_valid_call_fails_and_persistent_never_recovers():
    faults = FaultInjector("task", "S1", "salt")                 # S1: persistent
    assert faults.maybe_fail("other", eligible=False) is None    # not eligible, executed normally
    for _ in range(19):
        assert faults.maybe_fail("tool") is not None
    assert faults.maybe_fail("other") is None                    # only the first eligible tool is faulty
    assert faults.fault_reached and faults.target_tool == "tool"


def test_transient_recovery_rates_follow_the_tool_group():
    for group, expected in ((0, 0.3), (1, 0.7)):
        tool, recovered = first_tool_of_group(group), 0
        for task in range(2000):
            faults = FaultInjector(f"task-{task}", "S0", "salt")
            assert faults.maybe_fail(tool) is not None           # the first call always fails
            recovered += faults.maybe_fail(tool) is None         # recovery on the first re-call
        assert abs(recovered / 2000 - expected) < 0.04


def test_error_messages_follow_table_1():
    for condition, timeout_rate in (("S0", 0.65), ("S1", 0.35)):
        timeouts = sum(error_category(FaultInjector(f"t{i}", condition, "salt").maybe_fail("x")) == "timeout"
                       for i in range(4000))
        assert abs(timeouts / 4000 - timeout_rate) < 0.03


def test_draws_are_deterministic_and_salted():
    def trace(salt):
        faults = FaultInjector("task", "S2", salt)
        return [faults.maybe_fail("x") for _ in range(6)]
    assert trace("a") == trace("a")
    assert any(trace(f"s{i}") != trace("a") for i in range(10))
