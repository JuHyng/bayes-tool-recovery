"""OpenAI-compatible chat client for local vLLM servers, with a deterministic response cache.

Every request is cached under stable_hash(namespace, payload). With greedy decoding this makes runs
resumable, lets several methods share identical prefixes (all methods see the same conversation up
to the first fault), and lets a finished episode be re-run from the stored responses alone.
"""
import fcntl
import itertools
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

from .config import experiment
from .utils import read_json, stable_hash, write_json

DEFAULT_ACTION_TOKENS = 220


class ContextLimitExceeded(RuntimeError):
    """The conversation no longer fits the model context; the episode ends ("context_limit")."""


class InferenceServerError(RuntimeError):
    """Transport or server failure; the job runner retries the episode."""


class LLMClient:
    def __init__(self, endpoint: str, model: str, namespace: str, cache_dir, action_tokens: int = DEFAULT_ACTION_TOKENS,
                 chat_template_kwargs: dict | None = None, timeout: float = 180):
        self.endpoint = endpoint.rstrip("/")
        self.model, self.namespace = model, namespace
        self.cache_dir = Path(cache_dir)
        self.action_tokens = action_tokens
        self.chat_template_kwargs = chat_template_kwargs
        self.timeout = timeout
        self.usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "llm_calls": 0, "cache_hits": 0}
        self.requests = []          # one {"key", "input", "output"} entry per request, in order

    def payload(self, messages, tools=None, max_tokens: int = DEFAULT_ACTION_TOKENS) -> dict:
        """Request body. Tool-calling requests use the action token cap of the current stage."""
        generation = experiment()["generation"]
        limit = self.action_tokens if tools and max_tokens == DEFAULT_ACTION_TOKENS else max_tokens
        body = dict(model=self.model, messages=messages, temperature=generation["temperature"],
                    seed=generation["seed"], max_tokens=limit)
        if self.chat_template_kwargs is not None:
            body["chat_template_kwargs"] = self.chat_template_kwargs
        if tools:
            body.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
        return body

    def chat(self, messages, tools=None, max_tokens: int = DEFAULT_ACTION_TOKENS) -> dict:
        """Return the assistant message of one chat completion."""
        body = self.payload(messages, tools, max_tokens)
        key = stable_hash(self.namespace, body)
        record, cached = self._cached(key, body)
        usage = record["usage"]
        self.usage["llm_calls"] += 1
        self.usage["cache_hits"] += int(cached)
        self.usage["input_tokens"] += usage["prompt_tokens"]
        self.usage["output_tokens"] += usage["completion_tokens"]
        self.usage["total_tokens"] += usage["total_tokens"]
        self.requests.append({"key": key, "input": usage["prompt_tokens"], "output": usage["completion_tokens"]})
        return record["choice"]["message"]

    def _cached(self, key: str, body: dict):
        path = self.cache_dir / key[:2] / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        # One lock per prompt: concurrent episodes with the same prefix wait for a single response.
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            cached = path.is_file()
            if not cached:
                reply = self._post(body)
                if reply.get("model") != self.model:
                    raise InferenceServerError(f"{self.endpoint} served {reply.get('model')}, expected {self.model}")
                write_json(path, {"request": body, "choice": reply["choices"][0], "usage": reply["usage"]})
            return read_json(path), cached

    def _post(self, body: dict) -> dict:
        request = urllib.request.Request(f"{self.endpoint}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # loopback, ignore proxies
        try:
            with opener.open(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            if error.code == 400 and any(s in detail.lower() for s in ("context length", "maximum context")):
                raise ContextLimitExceeded("context_limit") from error
            raise InferenceServerError(f"HTTP {error.code}: {detail[:500]}") from error
        except OSError as error:
            raise InferenceServerError(str(error)) from error


class ClientFactory:
    """Creates one client per episode, distributing episodes over several identical endpoints."""

    def __init__(self, endpoints, **kwargs):
        self._endpoints = itertools.cycle(list(endpoints))
        self._lock = threading.Lock()
        self.kwargs = kwargs

    def __call__(self, **overrides) -> LLMClient:
        with self._lock:
            endpoint = next(self._endpoints)
        return LLMClient(endpoint, **{**self.kwargs, **overrides})
