"""A Chat Completions stream ends with ``event: hermes.context``: the context window the turn left
behind (occupancy, size, compactions, per-category estimate). ``usage.prompt_tokens`` sums every API
call of the turn, so a client drawing a context gauge from it overstates the fill on any tool-using
turn; this frame is the figure Desktop's gauge shows."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

CONTEXT = {"used": 30000, "max": 128000, "percent": 23, "estimated": False, "compressions": 2,
           "categories": [{"id": "system_prompt", "tokens": 4000}, {"id": "conversation", "tokens": 26000}]}


def _adapter(platform_cfg):
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter
    return APIServerAdapter(PlatformConfig.from_dict(platform_cfg))


def _frames(platform_cfg, usage):
    from aiohttp import web
    from gateway.platforms.api_server import ThreadSafeAsyncQueue

    adapter = _adapter(platform_cfg)
    written = []

    async def fake_agent():
        return {"final_response": "done", "completed": True}, usage

    async def run():
        stream_q = ThreadSafeAsyncQueue()
        stream_q.put_nowait("done")
        stream_q.put_nowait(None)
        agent_task = asyncio.ensure_future(fake_agent())
        resp = AsyncMock(spec=web.StreamResponse)
        resp.write = AsyncMock(side_effect=lambda data: written.append(data))
        resp.prepare = AsyncMock()
        req = MagicMock()
        req.headers = {}
        with patch("gateway.platforms.api_server.web.StreamResponse", return_value=resp):
            await adapter._write_sse_chat_completion(req, "cmpl-1", "m", 1, stream_q, agent_task)

    asyncio.run(run())
    return b"".join(written).decode().split("\n\n")


def _usage(**extra):
    return {"input_tokens": 90000, "output_tokens": 500, "total_tokens": 90500, **extra}


def test_stream_reports_the_context_window_before_the_finish_chunk():
    frames = _frames({"enabled": True, "token": "k"}, _usage(context=CONTEXT))
    context_at = next(i for i, f in enumerate(frames) if f.startswith("event: hermes.context\n"))
    assert json.loads(frames[context_at].split("data: ", 1)[1]) == CONTEXT
    finish_at = next(i for i, f in enumerate(frames) if '"finish_reason": "stop"' in f)
    assert context_at < finish_at
    finish = json.loads(frames[finish_at].split("data: ", 1)[1])
    # The OpenAI usage block keeps its three fields; the window rides only the named event.
    assert finish["usage"] == {"prompt_tokens": 90000, "completion_tokens": 500, "total_tokens": 90500}
    assert "hermes" not in finish


def test_strict_openai_clients_opted_out_of_named_events_get_no_context_frame():
    frames = _frames({"enabled": True, "token": "k", "tool_progress_events": False}, _usage(context=CONTEXT))
    assert not any("hermes.context" in f for f in frames)
    assert any('"content": "done"' in f for f in frames)


def test_no_context_frame_before_the_window_is_known():
    frames = _frames({"enabled": True, "token": "k"}, _usage(context=None))
    assert not any("hermes.context" in f for f in frames)


def _agent(**compressor):
    return SimpleNamespace(
        model="m", tools=[{"type": "function", "function": {"name": "terminal", "description": "run"}}],
        _memory_store=None, _memory_enabled=False, _user_profile_enabled=False,
        _turn_base_usage_anchor=None, _usage_anchor=None, _session_messages=[], session_id="sid",
        session_prompt_tokens=90000, session_completion_tokens=500, session_total_tokens=90500,
        context_compressor=SimpleNamespace(**compressor))


def _finish(agent, result):
    parts = {"stable": "identity", "context": "", "volatile": ""}
    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        return _adapter({"enabled": True, "token": "k"})._finish_turn_result(
            agent, result, "sid", route=None, requested_runtime=None, route_source="global",
            confirmed_runtime_lock=False)


def test_turn_usage_carries_occupancy_not_the_turns_spend():
    agent = _agent(context_length=128000, last_prompt_tokens=30000, compression_count=2)
    history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    _, usage = _finish(agent, {"final_response": "hi", "messages": history})
    context = usage["context"]
    assert (context["used"], context["max"], context["percent"]) == (30000, 128000, 23)
    assert context["compressions"] == 2 and context["estimated"] is False
    assert {c["id"] for c in context["categories"]} >= {"system_prompt", "tool_definitions", "conversation"}
    assert usage["input_tokens"] == 90000  # the spend is still reported, as spend
    json.dumps(usage)  # persisted with the admission result and written to the stream as is


def test_turn_usage_has_no_context_before_the_window_is_sized():
    _, usage = _finish(_agent(context_length=0, last_prompt_tokens=0), {"final_response": "hi", "messages": []})
    assert "context" not in usage  # omitted, never sent empty: exact-match consumers of usage see no change


def test_session_authority_api_turn_records_the_window_and_other_platforms_skip_it():
    from gateway.run_turn_runner import _attach_api_turn_context
    from gateway.session_api_turn import api_execution
    agent = _agent(context_length=128000, last_prompt_tokens=30000, compression_count=0)
    parts = {"stable": "identity", "context": "", "volatile": ""}
    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        chat = {"usage": {"input_tokens": 1}}
        _attach_api_turn_context(agent, {"messages": []}, chat)
        assert "context" not in chat["usage"]  # a Telegram / Discord turn pays nothing
        api = {"usage": {"input_tokens": 1}}
        token = api_execution.set({"settings": {}})
        try:
            _attach_api_turn_context(agent, {"messages": []}, api)
        finally:
            api_execution.reset(token)
    assert api["usage"]["context"]["used"] == 30000
