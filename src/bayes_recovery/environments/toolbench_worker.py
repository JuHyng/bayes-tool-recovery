"""Isolated process that executes the published ToolBench-X tool modules.

The tools are plain Python functions. To make every run deterministic and offline, the worker
  * blocks network, file and process system calls with seccomp (when libseccomp is available),
  * fixes time.time() and datetime.utcnow(), and seeds `random` per call,
  * creates one fresh module instance per episode ("session"), so tool state never leaks.
For the hazard versions used on development tasks, the benchmark's own fault hook (maybe_inject) is
disabled so that only the controlled fault of faults.py is active.

Protocol (one JSON object per line):
  {"uid", "session", "name", "args"} -> {"result": ...}
  {"session", "close": true}         -> {"result": null}
"""
import builtins
import contextlib
import ctypes
import datetime
import errno
import importlib
import io
import json
import os
import random
import sys
import time
import types
import urllib.error
import urllib.request
import warnings
from pathlib import Path
from zipfile import ZipFile

REPO_ROOT = Path(__file__).resolve().parents[3]      # kept free of package imports: only the modules below load
FIXED_TIME = 1767225600.0           # 2026-01-01 00:00 UTC, returned by time.time() inside tools


def lock_down() -> None:
    """Preload the tools' dependencies, then forbid network, file and process system calls."""
    for name in ("ast", "calendar", "collections", "copy", "csv", "dataclasses", "datetime", "decimal",
                 "hashlib", "html", "math", "re", "requests", "statistics", "string", "typing", "_strptime",
                 "encodings.idna", "encodings.utf_8_sig"):
        importlib.import_module(name)
    os.environ.clear()
    try:
        seccomp = ctypes.CDLL("libseccomp.so.2")
    except OSError:
        warnings.warn("libseccomp not found: tools run without system-call isolation", stacklevel=2)
        return
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    for name in ("socket", "connect", "open", "openat", "openat2", "creat", "execve", "execveat", "clone",
                 "clone3", "fork", "vfork", "unlink", "unlinkat", "rename", "renameat", "renameat2", "mkdir",
                 "mkdirat", "link", "symlink", "truncate", "ptrace", "kill"):
        number = seccomp.seccomp_syscall_resolve_name(name.encode())
        if number >= 0 and seccomp.seccomp_rule_add(context, 0x00050000 | errno.EPERM, number, 0):
            raise RuntimeError("cannot restrict " + name)
    if seccomp.seccomp_load(context):
        raise RuntimeError("cannot isolate the tool worker")
    seccomp.seccomp_release(context)


def no_network(*args, **kwargs):
    raise urllib.error.URLError("offline benchmark execution")


def no_local_file(*args, **kwargs):
    raise FileNotFoundError("No external input file in this benchmark episode")


class ExperimentDateTime(datetime.datetime):
    @classmethod
    def utcnow(cls):
        # The date-dependent tools use only the UTC calendar date.
        return cls(2026, 11, 22, 12)


def load_programs(task_file: str) -> dict:
    """Compile every ToolBench-X tool module before the sandbox closes file access.

    tool_source is "<zip archive relative to the repository root>!<member>".
    """
    with open(task_file) as handle:
        tasks = [task for task in map(json.loads, handle) if task["dataset"] == "ToolBench-X"]
    programs = {}
    for task in tasks:
        archive, member = task["tool_source"].split("!")
        with ZipFile(REPO_ROOT / archive) as zipped:
            filename = "<published-tool>" if task["hazards_disabled"] else "<toolbench-clean>"
            programs[task["uid"]] = dict(code=compile(zipped.read(member), filename, "exec"),
                                         public=set(task["tools"]), hazards_disabled=task["hazards_disabled"])
    return programs


def main(task_file: str) -> None:
    import requests
    programs = load_programs(task_file)
    lock_down()
    urllib.request.urlopen = no_network

    def offline(*args, **kwargs):
        raise requests.ConnectionError("offline benchmark execution")
    requests.get = offline
    time.time = lambda: FIXED_TIME
    sessions = {}
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        message = json.loads(line)
        session = message["session"]
        try:
            if message.get("close"):
                module = sessions.pop(session, None)
                if module is not None:
                    sys.modules.pop(module.__name__, None)
                result = None
            else:
                uid, name, args = message["uid"], message["name"], message["args"]
                program = programs[uid]
                if name not in program["public"]:
                    raise ValueError("Unknown public tool")
                with contextlib.redirect_stdout(io.StringIO()):
                    if session not in sessions:
                        prefix = "bench_" if program["hazards_disabled"] else "clean_"
                        module = types.ModuleType(prefix + session)
                        module.__file__ = "<published-tool>" if program["hazards_disabled"] else "<toolbench-clean>"
                        module.__dict__["__builtins__"] = dict(vars(builtins), open=no_local_file)
                        sys.modules[module.__name__] = module
                        exec(program["code"], module.__dict__)
                        if module.__dict__.get("datetime") is datetime.datetime:
                            module.datetime = ExperimentDateTime
                        if program["hazards_disabled"]:
                            module.maybe_inject = lambda failpoint, payload, context: payload
                        sessions[session] = module
                    random.seed(uid + name + json.dumps(args, sort_keys=True))
                    try:
                        result = getattr(sessions[session], name)(**args)
                    except Exception as error:  # a tool error is an observation, not a crash
                        result = {"error": f"{type(error).__name__}: {str(error)[:300]}"}
            reply = {"result": result}
        except Exception as error:
            reply = {"infrastructure_error": f"{type(error).__name__}: {error}"}
        print(json.dumps(reply, ensure_ascii=True, default=str, allow_nan=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
