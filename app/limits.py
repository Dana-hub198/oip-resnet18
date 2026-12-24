"""Small concurrency helpers shared by the HTTP and gRPC transports."""

from __future__ import annotations

import asyncio
import weakref

__all__ = ["LoopSemaphores"]


class LoopSemaphores:
    """One ``asyncio.Semaphore`` per running event loop.

    A single module-level semaphore would bind itself to whichever loop touches
    it first; test suites create one loop per ``TestClient``, so we keep a
    (weak) mapping instead.  The semaphore bounds how many CPU-heavy inference
    calls run at the same time: every extra caller waits instead of
    oversubscribing the cores (NumPy releases the GIL inside BLAS).
    """

    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("concurrency limit must be >= 1")
        self.limit = limit
        self._by_loop: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
            weakref.WeakKeyDictionary()
        )

    def get(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        semaphore = self._by_loop.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self.limit)
            self._by_loop[loop] = semaphore
        return semaphore
