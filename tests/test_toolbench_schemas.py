import pytest

from bayes_recovery.environments.toolbench_x import tool_schemas
from bayes_recovery.tool_status import error_category, is_failed_call

SOURCE = '''
from typing import List, Optional

def get_order(order_id: str, include_items: Optional[bool] = False) -> dict:
    """Return the order record.

    Longer description that is not part of the schema."""

def helper(x):
    pass
'''


def test_schemas_from_signatures_and_docstrings():
    schema = tool_schemas(SOURCE, {"get_order"})["get_order"]["function"]
    assert schema["description"] == "Return the order record."
    assert schema["parameters"] == {"type": "object", "required": ["order_id"], "properties": {
        "order_id": {"type": "string"}, "include_items": {"type": "boolean"}}}
    with pytest.raises(ValueError):
        tool_schemas(SOURCE, {"get_order", "missing_tool"})


def test_error_observation():
    assert error_category({"error": "Timeout"}) == "timeout"
    assert error_category({"error": "Service unavailable"}) == "server"
    assert error_category({"error": "Invalid tool name or arguments"}) is None   # argument error, no decision
    assert is_failed_call({"ok": False, "data": 1}) and not is_failed_call({"ok": True, "error": "x"})
