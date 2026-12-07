"""Tool status z, fault conditions, tool groups g and the error observation e_t (paper Sect. 3)."""
from .utils import stable_hash

# ---- Hidden tool status z ----------------------------------------------------------------------
NORMAL, TRANSIENT, PERSISTENT = "N", "T", "P"
FAULT_STATES = (TRANSIENT, PERSISTENT)

# ---- Fault conditions ------------------------------------------------------------------------
# Every task is run under four fault draws: two transient (S0, S2) and two persistent (S1, S3).
# The condition label is part of the random seed of the fault, so it must stay unchanged.
FAULT_CONDITIONS = {"S0": TRANSIENT, "S1": PERSISTENT, "S2": TRANSIENT, "S3": PERSISTENT}


def fault_state(condition: str) -> str:
    """True fault state of a condition (known only to the simulator and to development labels)."""
    return FAULT_CONDITIONS[condition]


# ---- Tool groups g -------------------------------------------------------------------------
TOOL_GROUPS = (0, 1)


def tool_group(tool_name: str) -> int:
    """Two tool groups defined by a hash of the tool name.

    The simulator uses the group to set the recovery probability of a transient fault, and the
    recovery policy uses the same group to condition q_g and the completion rates.
    """
    return int(stable_hash("group", tool_name)[:8], 16) % 2


# ---- Error observation e_t -------------------------------------------------------------------
# Error messages are mapped to six categories; the observation model L_z(e) is defined over them.
_ERROR_KEYWORDS = {
    "timeout": ("timeout", "timed out"),
    "capacity": ("too many requests", "concurrent connections", "temporarily locked", "rate limit", "throttl"),
    "access": ("forbidden", "license", "unauthorized", "legal reasons", "quota exhausted",
               "account suspended", "in your region"),
    "retired": ("retired", "deprecated", "discontinued", "removed", "tool not found", "not implemented"),
    "server": ("unavailable", "gateway", "server error", "upstream", "service error", "connection reset"),
}
ERROR_CATEGORIES = (*_ERROR_KEYWORDS, "other_service")


def error_category(result) -> str | None:
    """Category of a service error, or None when the result is not a service error.

    Argument errors such as "Invalid tool name or arguments" are not service errors: they are
    returned to the LLM without a recovery decision.
    """
    if not isinstance(result, dict) or "error" not in result:
        return None
    message = str(result["error"]).lower()
    for category, keywords in _ERROR_KEYWORDS.items():
        if any(keyword in message for keyword in keywords):
            return category
    if "service" in message:
        return "other_service"
    return None


def is_failed_call(result) -> bool:
    """Whether a tool result reports a failure (service or argument error)."""
    if isinstance(result, dict):
        if isinstance(result.get("ok"), bool):
            # Some tools return {"ok": false, ...} together with diagnostics.
            return not result["ok"]
        return bool(result.get("error"))
    return result is None
