"""Tool-calling LLM agent (ReAct-style loop with one tool call per turn).

The prompts below are the exact prompts used in the paper's experiments.
"""
import copy
import json
from functools import lru_cache

from jsonschema import Draft202012Validator

from .config import experiment

SYSTEM_PROMPT = ("Execute every part of the user request using the available tools. Use tool outputs for "
                 "dependent calls. Make one tool call at a time. Return the final answer when done. "
                 "When execution fails, use the observed feedback and available tools to continue if possible.")

# Alternative-call proposal of the proposed method (paper Sect. 4.4, "Candidate generation").
ALTERNATIVE_PROMPT = ("The latest tool call failed. Propose one concrete call to a different available tool "
                      "that can make progress toward completing the user's original request. Use the actual "
                      "tool-calling interface and supply its arguments from the request and observed results. "
                      "The failed tool is excluded from this candidate request. Consider the remaining tasks "
                      "and required intermediate information. If you cannot identify an appropriate call, "
                      "respond without a tool call.")

# Alternative route used by the fixed-retry and BTM baselines (a list of tool names).
ROUTE_PROMPT = ("Propose a different way to produce the same intermediate result as the failed tool, using "
                "only the available tools. Exclude later common steps and previously completed steps. "
                "Return only a JSON array of tool names in execution order. Return [] if unavailable.")
ROUTE_RETRY_SUFFIX = "\nUse exactly one valid JSON array without commentary."
ROUTE_STEP_HINT = "Execute the next step of the selected recovery path using {tool}."

# Self-reflection baseline (Reflexion-style note after an error).
REFLECTION_PROMPT = ("Briefly explain what failed and give a concrete next action based on the observed "
                     "results. Respond in one short sentence.")
REFLECTION_NOTE_PREFIX = "Recovery note: "


@lru_cache(maxsize=4096)
def _schema_validator(schema_json: str) -> Draft202012Validator:
    schema = json.loads(schema_json)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


class ToolCallingAgent:
    def __init__(self, query: str, tools: list, client):
        self.client = client
        self.tools = tools
        self.tool_names = {t["function"]["name"] for t in tools}
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query}]
        self.num_calls = 0

    # ---- core loop ----------------------------------------------------------------------------
    def next_action(self, hint: str | None = None, allowed: list | None = None):
        """Ask the LLM for the next step. Returns ((tool, arguments), None) or (None, final_answer)."""
        conversation = self.messages.copy()
        if hint:
            conversation += [{"role": "user", "content": hint}]
        tools = self.tools if not allowed else [t for t in self.tools if t["function"]["name"] in allowed]
        message = self.client.chat(conversation, tools=tools)
        calls = message.get("tool_calls") or []
        if not calls:
            return None, message.get("content") or ""
        function = calls[0]["function"]
        try:
            arguments = json.loads(function["arguments"])
        except (TypeError, ValueError):
            arguments = function["arguments"]
        return (function["name"], arguments), None

    def record_call(self, tool: str, arguments, result) -> None:
        """Append the executed call and its observation to the conversation."""
        self.num_calls += 1
        call_id = f"call-{self.num_calls}"
        self.messages.extend([
            {"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function", "function": {
                "name": tool, "arguments": json.dumps(arguments, sort_keys=True, ensure_ascii=False)}}]},
            {"role": "tool", "tool_call_id": call_id, "name": tool,
             "content": json.dumps(result, sort_keys=True, ensure_ascii=False)}])

    def add_note(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def last_call(self) -> dict:
        """The most recent tool call as {"tool", "arguments"}; the retry candidate copies it."""
        function = self.messages[-2]["tool_calls"][0]["function"]
        return {"tool": function["name"], "arguments": json.loads(function["arguments"])}

    # ---- recovery helpers ---------------------------------------------------------------------
    def propose_alternative(self, failed_tool: str):
        """One concrete call to a different tool, proposed by the LLM and checked for validity.

        Returns (candidate, status); candidate is None unless status == "valid".
        """
        allowed = sorted(self.tool_names - {failed_tool})
        if not allowed:
            return None, "no_other_tool"
        action, _ = self.next_action(ALTERNATIVE_PROMPT, allowed)
        if action is None:
            return None, "no_tool_call"
        tool, arguments = action
        if tool not in allowed or not isinstance(arguments, dict):
            return None, "invalid_tool_or_arguments"
        schema = next(t["function"]["parameters"] for t in self.tools if t["function"]["name"] == tool)
        if not arguments.keys() <= schema.get("properties", {}).keys():
            return None, "unexpected_argument"
        if not _schema_validator(json.dumps(schema, sort_keys=True)).is_valid(arguments):
            return None, "schema_mismatch"
        return {"tool": tool, "arguments": copy.deepcopy(arguments)}, "valid"

    def propose_route(self, failed_tool: str) -> list:
        """Alternative route as a list of tool names (fixed-retry and BTM baselines)."""
        prompt = ROUTE_PROMPT + "\nAvailable tools:\n" + "\n".join(
            t["function"]["name"] + " — " + t["function"].get("description", "")[:200] for t in self.tools)
        for attempt in range(2):
            request = prompt if not attempt else prompt + ROUTE_RETRY_SUFFIX
            reply = self.client.chat(self.messages + [{"role": "user", "content": request}],
                                     max_tokens=experiment()["generation"]["route_tokens"])
            text = (reply.get("content") or "").strip()
            try:
                route, _ = json.JSONDecoder().raw_decode(text[text.index("["):])
                if isinstance(route, list) and all(isinstance(t, str) and t in self.tool_names and t != failed_tool
                                                   for t in route):
                    return route
            except (ValueError, TypeError):
                continue
        return []

    def reflect(self) -> str:
        """Self-reflection: a one-sentence note on the failure, appended to the conversation."""
        reply = self.client.chat(self.messages + [{"role": "user", "content": REFLECTION_PROMPT}],
                                 max_tokens=experiment()["generation"]["reflection_tokens"])
        text = reply.get("content") or ""
        self.add_note(REFLECTION_NOTE_PREFIX + text)
        return text
