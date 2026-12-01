"""Limit live model sessions per replica and keep all turns of a session together."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager

from aiohttp import ClientError


class ReplicaSessions:
    def __init__(self, keys, limit, sample_load=None):
        if not keys or any(not isinstance(k, str) or not k for k in keys) or len(set(keys)) != len(keys):
            raise ValueError("Expected a distinct affinity header value for every replica")
        if type(limit) is not int or limit < 1:
            raise ValueError("Expected a positive per-replica session limit")
        self.keys = tuple(keys)
        self.limit = limit
        self.active = [0] * len(keys)
        self.inflight = [0] * len(keys)
        self.condition = asyncio.Condition()
        self.sample_load = sample_load
        self.last_sample = None
        self.sample_after = 0
        self.sample_lock = asyncio.Lock()

    async def refresh_load(self):
        if self.sample_load is None:
            return
        async with self.sample_lock:
            if time.monotonic() < self.sample_after:
                return
            try:
                self.last_sample = await self.sample_load(self.keys)
            except (ClientError, TimeoutError, ValueError) as exc:
                self.last_sample = None
                logging.getLogger(__name__).warning("Using local in-flight counts for replica admission (%s)",
                                                   type(exc).__name__)
            self.sample_after = time.monotonic() + 2

    async def acquire(self):
        await self.refresh_load()
        async with self.condition:
            await self.condition.wait_for(lambda: min(self.active) < self.limit)
            available = (i for i, count in enumerate(self.active) if count < self.limit)
            observed = self.last_sample or self.inflight
            replica = min(available, key=lambda i: (max(self.inflight[i], observed[i]), self.active[i], i))
            self.active[replica] += 1
            return replica

    @asynccontextmanager
    async def session(self, client, on_assignment):
        bound = _BoundClient(client, self, on_assignment)
        try:
            yield bound
        finally:
            if bound.replica is not None:
                async with self.condition:
                    self.active[bound.replica] -= 1
                    self.condition.notify_all()


class _BoundClient:
    def __init__(self, client, pool, on_assignment):
        self.client = client
        self.model = client.model
        self.pool = pool
        self.on_assignment = on_assignment
        self.replica = None

    async def generate(self, messages, sampling, request_id, **kwargs):
        if self.replica is None:
            self.replica = await self.pool.acquire()
            self.on_assignment(self.replica, list(self.pool.active), list(self.pool.inflight))
        replica = self.replica
        kwargs["session_id"] = self.pool.keys[replica]
        self.pool.inflight[replica] += 1
        try:
            return await self.client.generate(messages, sampling, request_id, **kwargs)
        finally:
            self.pool.inflight[replica] -= 1
