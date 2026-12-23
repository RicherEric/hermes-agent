"""A reasoning turn on a local llama.cpp / vLLM server sends ``chat_template_kwargs.enable_thinking``.

Those servers switch thinking on in the chat template, not from ``reasoning_effort``. A llama.cpp
server started with ``--reasoning off`` passes the effort through as a template variable next to
``enable_thinking=false``, and Qwen-style templates raise "Conflicting thinking settings" on that
pair: every turn that asked for reasoning got HTTP 500 on all retries. The server type comes from
the real ``detect_local_server_type`` probe against a stand-in server on a free local port.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


def _serve(routes: dict[str, dict]):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = routes.get(self.path)
            self.send_response(200 if body is not None else 404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body or {}).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def llamacpp_url():
    server = _serve({"/v1/props": {"default_generation_settings": {}}, "/props": {"default_generation_settings": {}}})
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


@pytest.fixture
def ollama_url():
    server = _serve({"/api/tags": {"models": []}})
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def _kwargs(base_url, reasoning_config):
    import tools.schemas  # plugin discovery registers the custom profile
    import providers
    from agent.transports.chat_completions import ChatCompletionsTransport

    return ChatCompletionsTransport().build_kwargs(
        model="qwen4-35b-a3b", messages=[{"role": "user", "content": "ping"}], tools=None,
        provider_profile=providers.get_provider_profile("custom"), reasoning_config=reasoning_config,
        base_url=base_url, provider_name="custom",
    )


def test_reasoning_turn_on_llamacpp_switches_the_template_on(llamacpp_url):
    kwargs = _kwargs(llamacpp_url, {"enabled": True, "effort": "low"})
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}


def test_turn_without_reasoning_leaves_the_server_default(llamacpp_url):
    kwargs = _kwargs(llamacpp_url, {"enabled": False})
    assert kwargs["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in kwargs.get("extra_body", {})


def test_ollama_gets_no_template_kwargs(ollama_url):
    kwargs = _kwargs(ollama_url, {"enabled": True, "effort": "high"})
    assert kwargs["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in kwargs.get("extra_body", {})


def test_hosted_endpoint_gets_no_template_kwargs():
    kwargs = _kwargs("https://open.bigmodel.cn/api/paas/v4", {"enabled": True, "effort": "high"})
    assert "chat_template_kwargs" not in kwargs.get("extra_body", {})
