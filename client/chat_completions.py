"""Streaming multimodal Chat Completions for OpenAI-compatible model services."""

import asyncio
import json
import time
from urllib.parse import urlsplit

import aiohttp


class ChatContextLimit(ValueError):
    """The model server could not admit the conversation at its context limit."""


async def check_context_error(response, request_id):
    if response.status == 400:
        error = (await response.content.read(8192)).lower()
        if any(marker in error for marker in (b"context_length_exceeded", b"maximum context length",
                                              b"exceeds the context length")):
            raise ChatContextLimit(f"Chat context exhausted for {request_id}")


class ChatCompletions:
    def __init__(self, session, base_url, key, model, *, capture_token_ids=False,
                 stream_token_ids=False, session_header=None, budget_via_render=False):
        url = urlsplit(base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.password is not None or url.query or url.fragment):
            raise ValueError("Expected an HTTP(S) service address without credentials or query parameters")
        self.url = base_url.rstrip("/").removesuffix("/v1") + "/v1/chat/completions"
        self.session = session
        self.headers = {"Authorization": "Bearer " + key} if key else {}
        self.capture_token_ids = capture_token_ids
        self.stream_token_ids = stream_token_ids
        self.session_header = session_header
        self.budget_via_render = budget_via_render
        if capture_token_ids:
            self.headers["X-Return-Token-Ids"] = "1"
        self.model = model

    async def replica_loads(self, keys):
        url = self.url.removesuffix("/v1/chat/completions") + "/metrics"

        async def load(key):
            headers = {**self.headers, self.session_header: key}
            async with self.session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=4),
                                        allow_redirects=False) as response:
                response.raise_for_status()
                lines = (await response.text()).splitlines()
            total = 0
            for name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
                values = [float(line.split()[1]) for line in lines if line.startswith(name + "{")]
                if not values or any(not value.is_integer() or value < 0 for value in values):
                    raise ValueError(f"Missing or invalid replica load metric {name}")
                total += int(sum(values))
            return total

        return await asyncio.gather(*(load(key) for key in keys))

    async def generate(self, messages, sampling, request_id, *, session_id=None,
                       episode_budget=None, first_prompt_tokens=None):
        payload = dict(model=self.model, messages=messages, stream=True,
                       stream_options={"include_usage": True}, **sampling)
        if self.stream_token_ids:
            payload["return_token_ids"] = True
        headers = self.headers.copy()
        if self.session_header and session_id:
            headers[self.session_header] = session_id
        wall_start = time.time()
        start = time.monotonic()
        counted_prompt = None
        for attempt in range(3):
            rid = f"{request_id}-{attempt}" if attempt else request_id
            try:
                if self.budget_via_render and episode_budget is not None and counted_prompt is None:
                    # Use the model service's generation template and multimodal processor
                    # so the budget includes prior reasoning and expanded image tokens.
                    async with self.session.post(self.url + "/render", json=payload, headers=headers,
                                                 allow_redirects=False) as rendered:
                        await check_context_error(rendered, rid)
                        rendered.raise_for_status()
                        inputs = await rendered.json()
                    counted_prompt = len(inputs["token_ids"])
                    origin = counted_prompt if first_prompt_tokens is None else first_prompt_tokens
                    remaining = min(episode_budget + origin - counted_prompt,
                                    inputs["sampling_params"]["max_tokens"])
                    del inputs
                    if remaining <= 0:
                        raise ChatContextLimit(f"Episode budget exhausted before generation for {rid}")
                    payload.pop("max_tokens", None)
                    payload["max_completion_tokens"] = remaining
                # vLLM includes the entire prompt ID array in the first SSE frame
                # when native token IDs are requested, including for long image histories.
                async with self.session.post(self.url, json=payload, allow_redirects=False,
                                             read_bufsize=4 * 1024**2 if self.stream_token_ids else None,
                                             headers={**headers, "X-Request-Id": rid}) as response:
                    if response.status == 200:
                        reply = await read_completion(response.content, capture_token_ids=self.capture_token_ids,
                                                      request_start=start, require_stream_ids=self.stream_token_ids)
                        if counted_prompt is not None:
                            if reply["usage"]["prompt_tokens"] != counted_prompt:
                                raise ValueError("Chat render and generation disagree on prompt length")
                            if reply["usage"]["completion_tokens"] > payload["max_completion_tokens"]:
                                raise ValueError("Model generated beyond the episode budget")
                            reply["max_completion_tokens"] = payload["max_completion_tokens"]
                        reply["timing"].update(started_at=wall_start, elapsed_s=time.monotonic() - start,
                                               retries=attempt)
                        return reply
                    await check_context_error(response, rid)
                    if response.status not in {429, 502, 503, 504} or attempt == 2:
                        raise RuntimeError(f"Chat Completions returned HTTP {response.status} for {rid}")
            except (aiohttp.ClientSSLError, aiohttp.ServerFingerprintMismatch):
                raise
            except aiohttp.ClientResponseError as exc:
                if exc.status not in {429, 502, 503, 504} or attempt == 2:
                    raise
            except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, EOFError, TimeoutError):
                if attempt == 2:
                    raise
            await asyncio.sleep(2 ** (attempt + 1))


async def read_completion(lines, *, capture_token_ids=False, request_start=None, require_stream_ids=False):
    answer, reasoning = [], []
    token_ids = []
    finish = usage = None
    first_ids = first_text = None
    streamed_ids = []
    async for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if finish not in {"length", "stop"} or usage is None:
                raise ValueError("Chat completion lacks a finish reason or final token usage")
            if not all(type(usage.get(k)) is int and usage[k] >= 0
                       for k in ("prompt_tokens", "completion_tokens")):
                raise ValueError("Invalid server token usage")
            message = {"role": "assistant", "content": "".join(answer)}
            if reasoning:
                message["reasoning_content"] = "".join(reasoning)
            reply = {"message": message, "finish_reason": finish, "usage": usage}
            if capture_token_ids:
                if len(token_ids) != usage["completion_tokens"]:
                    raise ValueError("Sampled token ID count differs from completion usage")
                reply["output_token_ids"] = token_ids
            if require_stream_ids:
                if len(streamed_ids) != usage["completion_tokens"]:
                    raise ValueError("Streamed token ID count differs from completion usage")
                if capture_token_ids and streamed_ids != token_ids:
                    raise ValueError("Token ID streams disagree")
                reply["output_token_ids"] = streamed_ids
            if request_start is not None:
                first = first_ids if first_ids is not None else first_text
                reply["timing"] = {"ttft_s": first - request_start if first is not None else None,
                                   "first_event": "token_ids" if first_ids is not None else
                                                  ("text_delta" if first_text is not None else None)}
            return reply
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError("Model service sent an error in the completion stream")
        usage = event.get("usage") or usage
        extension = event.get("sglext") or {}
        if capture_token_ids and "output_token_ids" in extension:
            ids = extension["output_token_ids"]
            if (extension.get("index") != 0 or not isinstance(ids, list)
                    or not all(type(token) is int and token >= 0 for token in ids)):
                raise ValueError("Invalid sampled token IDs")
            token_ids.extend(ids)
        for choice in event["choices"]:
            if choice["index"] != 0 or finish is not None:
                raise ValueError("Unexpected chat completion choice")
            delta = choice["delta"]
            ids = choice.get("token_ids") or []
            if ids:
                if first_ids is None:
                    first_ids = time.monotonic()
                if require_stream_ids:
                    if not isinstance(ids, list) or not all(type(token) is int and token >= 0 for token in ids):
                        raise ValueError("Invalid streamed token IDs")
                    streamed_ids.extend(ids)
            if delta.get("content"):
                answer.append(delta["content"])
            thought = delta.get("reasoning_content") or delta.get("reasoning")
            if first_text is None and (thought or delta.get("content")):
                first_text = time.monotonic()
            if thought:
                reasoning.append(thought)
            finish = choice.get("finish_reason")
    raise EOFError("Interrupted chat completion")
