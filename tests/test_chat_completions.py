import json
import time
import unittest

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from client.chat_completions import ChatCompletions, ChatContextLimit, read_completion


class ChatCompletionTests(unittest.IsolatedAsyncioTestCase):
    async def test_budget_counts_rendered_observation_before_generating(self):
        limits = []

        async def render(request):
            return web.json_response({"token_ids": [1] * 15, "sampling_params": {"max_tokens": 300}})

        async def generate(request):
            body = await request.json()
            limits.append(body["max_completion_tokens"])
            return web.Response(text=(
                'data: {"choices":[{"index":0,"finish_reason":"length","delta":{"content":"x"}}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":15,"completion_tokens":1}}\n\n'
                'data: [DONE]\n\n'
            ), content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions/render", render)
        app.router.add_post("/v1/chat/completions", generate)
        async with TestServer(app) as server, ClientSession() as session:
            client = ChatCompletions(session, str(server.make_url("/")), "", "model", budget_via_render=True)
            reply = await client.generate([], {}, "last", episode_budget=6, first_prompt_tokens=10)
            self.assertEqual(reply["max_completion_tokens"], 1)
            with self.assertRaises(ChatContextLimit):
                await client.generate([], {}, "exhausted", episode_budget=5, first_prompt_tokens=10)
        self.assertEqual(limits, [1])

    async def test_long_prompt_metadata_fits_before_the_first_output_token(self):
        async def serve(request):
            self.assertEqual(request.headers.get("X-PEAR-Session"), "trial-1")
            self.assertTrue((await request.json())["return_token_ids"])
            metadata = {"prompt_token_ids": [248001] * 100_000, "choices": [
                {"index": 0, "delta": {"role": "assistant"}}]}
            frames = [metadata, {"choices": [{"index": 0, "token_ids": [9],
                      "delta": {"content": "ok"}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": {"prompt_tokens": 100_000, "completion_tokens": 1}}]
            body = "".join("data: " + json.dumps(frame) + "\n\n" for frame in frames)
            return web.Response(text=body + "data: [DONE]\n\n", content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", serve)
        async with TestServer(app) as server, ClientSession() as session:
            client = ChatCompletions(session, str(server.make_url("/")), "", "served-name",
                                     stream_token_ids=True, session_header="X-PEAR-Session")
            result = await client.generate([], {}, "turn", session_id="trial-1")
            self.assertEqual(result["timing"]["first_event"], "token_ids")
            self.assertEqual(result["usage"]["completion_tokens"], 1)

    async def test_token_timing_counts_speculative_chunks_and_ignores_role_frame(self):
        start = time.monotonic()
        first_token = []

        async def stream(count):
            yield b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}'
            first_token.append(time.monotonic() - start)
            yield b'data: {"choices":[{"index":0,"delta":{},"token_ids":[7,8]}]}'
            yield b'data: {"choices":[{"index":0,"delta":{"content":"act"},"token_ids":[9],"finish_reason":"stop"}]}'
            usage = {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": count}}
            yield b"data: " + json.dumps(usage).encode()
            yield b"data: [DONE]"

        result = await read_completion(stream(3), request_start=start, require_stream_ids=True)
        self.assertEqual(result["timing"]["first_event"], "token_ids")
        self.assertEqual(result["output_token_ids"], [7, 8, 9])
        self.assertGreaterEqual(result["timing"]["ttft_s"], first_token[0])
        self.assertEqual(result["message"]["content"], "act")
        with self.assertRaisesRegex(ValueError, "count differs"):
            await read_completion(stream(2), request_start=start, require_stream_ids=True)

    async def test_sampled_ids_are_archived_separately_from_assistant_history(self):
        async def stream(count):
            events = [
                {"choices": [], "sglext": {"index": 0, "output_token_ids": [9]}},
                {"choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": "stop"}]},
                {"choices": [], "sglext": {"index": 0, "output_token_ids": [42]}},
                {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": count}},
            ]
            for event in events:
                yield ("data: " + json.dumps(event)).encode()
            yield b"data: [DONE]"
        reply = await read_completion(stream(2), capture_token_ids=True)
        self.assertEqual(reply["output_token_ids"], [9, 42])
        self.assertEqual(reply["message"], {"role": "assistant", "content": "a"})
        with self.assertRaisesRegex(ValueError, "token ID count"):
            await read_completion(stream(3), capture_token_ids=True)

    async def test_same_multimodal_request_and_history_for_both_reasoning_fields(self):
        observed = []
        usages = {"prompt_tokens": 130, "completion_tokens": 17}
        async def serve(request):
            observed.append(await request.json())
            field = ("reasoning", "reasoning_content")[len(observed) - 1]
            events = [
                {"choices": [{"index": 0, "delta": {field: "history"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": "action"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": usages},
            ]
            body = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            return web.Response(text=body + "data: [DONE]\n\n", content_type="text/event-stream")
        app = web.Application()
        app.router.add_post("/v1/chat/completions", serve)
        user = {"role": "user", "content": [{"type": "text", "text": "[wrist]"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}
        messages = [{"role": "system", "content": "Return an action."}, user]
        async with TestServer(app) as server, ClientSession() as session:
            for path in ("/", "/v1"):
                client = ChatCompletions(session, str(server.make_url(path)), "", "served-name")
                reply = await client.generate(messages, {"temperature": 1.0}, "test")
                self.assertEqual(reply["message"], {"role": "assistant", "content": "action",
                                                    "reasoning_content": "history"})
                self.assertEqual(reply["usage"], usages)
        self.assertEqual(observed[0], observed[1])
        self.assertEqual(observed[0]["messages"], messages)
        self.assertNotIn("tools", observed[0])

    async def test_interrupted_or_unmetered_turn_cannot_advance_the_simulator(self):
        async def incomplete():
            yield b'data: {"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}'
        with self.assertRaises(EOFError):
            await read_completion(incomplete())
        async def missing_usage():
            yield b'data: {"choices":[{"index":0,"delta":{"content":"action"},"finish_reason":"stop"}]}'
            yield b'data: [DONE]'
        with self.assertRaisesRegex(ValueError, "usage"):
            await read_completion(missing_usage())
