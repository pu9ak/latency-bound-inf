"""The OpenAI-style chat client: one image and a prompt per request, reply streamed as SSE.

Speaks the protocol llama-server's /v1/chat/completions serves. The body is
built once per image before timing starts; each send streams the reply and
times its first and last tokens as they arrive. The engine's own timings
(llama-server's `timings` block) are kept apart from those client-observed times.
"""

import base64
import json
import time
from contextlib import asynccontextmanager

import httpx

from harness.engines.base import Reply

PROTOCOL = "openai-chat-sse"


class OpenAIChatClient:
    name = "openai-chat"
    protocol = PROTOCOL

    def __init__(self, request_timeout_s: float = 300.0):
        self.request_timeout_s = request_timeout_s

    def prepare(self, image_png: bytes, prompt: str, max_tokens: int) -> bytes:
        return encode_request(image_png, prompt, max_tokens)

    @asynccontextmanager
    async def session(self, endpoint: str):
        """One HTTP connection pool to `endpoint` (a base URL) for every send in the block."""
        async with httpx.AsyncClient(timeout=self.request_timeout_s) as client:

            async def send_body(body: bytes) -> Reply:
                return await send(client, endpoint, body)

            yield send_body

    def describe(self) -> dict:
        return {
            "name": self.name,
            "protocol": self.protocol,
            "request_timeout_s": self.request_timeout_s,
            "stream": True,
            "temperature": 0,
            "ignore_eos": True,
            "cache_prompt": False,
        }


def encode_request(image_png: bytes, prompt: str, n_output_tokens: int) -> bytes:
    """OpenAI-style chat request with one image, forced to exactly n_output_tokens tokens.

    Returns the serialized JSON body. Call this before timing starts: a full-size
    image is several megabytes of base64, and encoding it is not the engine's cost.
    """
    image_url = "data:image/png;base64," + base64.b64encode(image_png).decode()
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": n_output_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        # Fixed output length: keep generating past the end-of-sequence token,
        # so every request decodes the same number of tokens.
        "ignore_eos": True,
        # Don't reuse the previous request's prompt cache; every request pays full prefill.
        "cache_prompt": False,
    }
    return json.dumps(body).encode()


def parse_stream_line(line: str) -> dict | None:
    """Decode one server-sent-events line. Returns None for blank lines and the end marker."""
    if not line.startswith("data: "):
        return None
    payload = line.removeprefix("data: ")
    if payload == "[DONE]":
        return None
    return json.loads(payload)


async def send(client: httpx.AsyncClient, url: str, body: bytes) -> Reply:
    """Send one streaming request and time its first and last tokens on arrival."""
    t_first_token = None
    t_last_token = None
    text_parts = []
    usage = {}
    timings = {}

    async with client.stream(
        "POST",
        f"{url}/v1/chat/completions",
        content=body,
        headers={"Content-Type": "application/json"},
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            chunk = parse_stream_line(line)
            if chunk is None:
                continue
            for choice in chunk.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if content:
                    t_last_token = time.monotonic()
                    if t_first_token is None:
                        t_first_token = t_last_token
                    text_parts.append(content)
            usage = chunk.get("usage", usage)
            timings = chunk.get("timings", timings)

    if t_last_token is None:  # no content came back; fall back to end of stream
        t_last_token = time.monotonic()

    return Reply(
        t_first_token=t_first_token,
        t_last_token=t_last_token,
        text="".join(text_parts),
        n_prompt_tokens=usage.get("prompt_tokens"),
        n_output_tokens=usage.get("completion_tokens"),
        engine_prompt_ms=timings.get("prompt_ms"),
        engine_decode_ms=timings.get("predicted_ms"),
    )
