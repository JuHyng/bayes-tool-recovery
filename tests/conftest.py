"""Small fakes shared by the tests (no GPU, network or benchmark data needed)."""
import json

import pytest

from bayes_recovery.faults import FaultInjector


def tool(name: str, description: str = "", required=("item",)) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in required},
                       "required": list(required)}}}


def call(name: str, arguments: dict) -> dict:
    """Assistant message with one tool call."""
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def answer(text: str) -> dict:
    return {"role": "assistant", "content": text}


class ScriptedClient:
    """Returns pre-defined assistant messages in order and records what it was asked."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.asked = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "llm_calls": 0, "cache_hits": 0}
        self.requests = []

    def chat(self, messages, tools=None, max_tokens=220):
        self.asked.append({"messages": messages, "tools": [t["function"]["name"] for t in tools or []]})
        self.usage["llm_calls"] += 1
        return self.replies.pop(0)


class LookupEnv:
    """Two lookup services that return the code of an item; one controlled fault per episode."""

    def __init__(self, condition: str = "S1", salt: str = "test"):
        self.query = "Find the code for item violet."
        self.tools = [tool("backup_lookup", "Alternative lookup service."), tool("primary_lookup", "Look up a code.")]
        self.faults = FaultInjector("task-1", condition, salt)
        self.closed = False

    @property
    def fault_reached(self):
        return self.faults.fault_reached

    def call(self, name, arguments):
        if name not in {t["function"]["name"] for t in self.tools} or set(arguments) != {"item"}:
            return {"error": "Invalid tool name or arguments"}, False
        error = self.faults.maybe_fail(name)
        if error is not None:
            return error, True
        return {"code": "VX7492"}, False

    def score(self, final_answer):
        return final_answer.strip() == "VX7492"

    def close(self):
        self.closed = True


@pytest.fixture
def lookup_env():
    return LookupEnv
