"""Benchmark environments. Each environment exposes:

    env.query          user request shown to the agent
    env.tools          OpenAI-style tool schemas, sorted by name
    env.call(tool, arguments) -> (result, injected)   injected=True when the fault injector failed the call
    env.score(final_answer) -> bool
    env.fault_reached  whether the injected fault was hit in this episode
    env.close()
"""
