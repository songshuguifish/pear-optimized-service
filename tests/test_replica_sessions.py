import asyncio
import unittest
from contextlib import AsyncExitStack

from client.replica_sessions import ReplicaSessions


class Client:
    model = "test"

    async def generate(self, messages, sampling, request_id, *, session_id):
        if isinstance(messages, asyncio.Event):
            await messages.wait()
        return session_id


class ReplicaSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_capacity_affinity_and_cancelled_session(self):
        pool = ReplicaSessions(["a", "b"], 32)
        client = Client()
        async with AsyncExitStack() as stack:
            bounds = [
                await stack.enter_async_context(pool.session(client, lambda *_: None))
                for _ in range(64)
            ]
            first = await asyncio.gather(*(b.generate([], {}, "first") for b in bounds))
            self.assertEqual(pool.active, [32, 32])
            second = await asyncio.gather(*(b.generate([], {}, "second") for b in bounds))
            self.assertEqual(second, first)
            async with pool.session(client, lambda *_: None) as extra:
                pending = asyncio.create_task(extra.generate([], {}, "waiting"))
                await asyncio.sleep(0)
                self.assertFalse(pending.done())
                pending.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await pending
                self.assertEqual(pool.active, [32, 32])
        self.assertEqual(pool.active, [0, 0])

    async def test_new_session_prefers_less_busy_replica(self):
        pool = ReplicaSessions(["a", "b"], 32)
        event = asyncio.Event()
        async with AsyncExitStack() as stack:
            a, b, c = [await stack.enter_async_context(pool.session(Client(), lambda *_: None)) for _ in range(3)]
            self.assertEqual(await a.generate([], {}, "a"), "a")
            self.assertEqual(await b.generate([], {}, "b"), "b")
            waiting = asyncio.create_task(a.generate(event, {}, "a2"))
            await asyncio.sleep(0)
            self.assertEqual(await c.generate([], {}, "c"), "b")
            event.set()
            self.assertEqual(await waiting, "a")

    async def test_engine_backlog_affects_first_assignment_only(self):
        async def sample(keys):
            return [14, 3]

        pool = ReplicaSessions(["a", "b"], 32, sample)
        async with pool.session(Client(), lambda *_: None) as bound:
            self.assertEqual(await bound.generate([], {}, "first"), "b")
            pool.last_sample = [0, 32]
            self.assertEqual(await bound.generate([], {}, "next"), "b")
