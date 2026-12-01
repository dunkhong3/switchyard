"""Embedding the routing text, which turns it into a vector of 384 numbers (design section 7.2).

The default embedder is `BAAI/bge-small-en-v1.5` through fastembed, which runs
the model with ONNX on the CPU, and tests use the `hash` embedder, which needs
no download because it hashes words into the vector's slots. Embedding is the
only slow step before a decision, so `EmbeddingService` keeps an LRU cache by
the text's hash and gathers requests that arrive within a couple of
milliseconds into one batch on a thread pool, which keeps the event loop free.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import re
from collections import OrderedDict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

EMBED_DIM = 384
Vector = npt.NDArray[np.float32]
_WORD = re.compile(r"\w+")


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        """One unit-length row per text."""
        ...


def _normalize(rows: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (rows / norms).astype(np.float32)


class HashEmbedder:
    """Words and word pairs hashed into signed slots, which is deterministic and needs no model."""

    def __init__(self, dim: int = EMBED_DIM) -> None:
        self.dim = dim
        self.name = f"hash@{dim}"

    def _slot(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, 1.0 if value >> 63 else -1.0

    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        rows = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            words = _WORD.findall(text.lower())
            for token in words + [f"{a} {b}" for a, b in itertools.pairwise(words)]:
                slot, sign = self._slot(token)
                rows[i, slot] += sign
        return _normalize(rows)


class FastEmbedEmbedder:
    """A fastembed model, loaded on first use because loading may download its files."""

    def __init__(self, model: str, threads: int = 2) -> None:
        self.model = model
        self.threads = threads
        self.name = f"fastembed:{model}"
        self.dim = EMBED_DIM
        self._impl: Any = None

    def load(self) -> None:
        if self._impl is None:
            from fastembed import TextEmbedding

            self._impl = TextEmbedding(model_name=self.model, threads=self.threads)

    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        self.load()
        rows = np.array(list(self._impl.embed(list(texts))), dtype=np.float32)
        return _normalize(rows)


def make_embedder(model: str, threads: int = 2) -> Embedder:
    if model == "hash" or model.startswith("hash@"):
        dim = int(model.split("@", 1)[1]) if "@" in model else EMBED_DIM
        return HashEmbedder(dim)
    return FastEmbedEmbedder(model, threads)


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class EmbeddingService:
    """Cached, micro-batched embedding off the event loop."""

    def __init__(
        self,
        embedder: Embedder,
        *,
        max_items: int = 16,
        max_wait_ms: float = 2.0,
        cache_size: int = 50_000,
        threads: int = 2,
    ) -> None:
        self.embedder = embedder
        self.max_items = max(1, max_items)
        self.max_wait_s = max(0.0, max_wait_ms / 1000.0)
        self.cache_size = cache_size
        self._cache: OrderedDict[str, Vector] = OrderedDict()
        self._pending: list[tuple[str, str, asyncio.Future[Vector]]] = []
        self._timer: asyncio.TimerHandle | None = None
        self._pool = ThreadPoolExecutor(max_workers=max(1, threads), thread_name_prefix="embed")
        self.batches = 0
        self.hits = 0

    def cached(self, text: str) -> Vector | None:
        key = text_key(text)
        vector = self._cache.get(key)
        if vector is not None:
            self._cache.move_to_end(key)
        return vector

    def _store(self, key: str, vector: Vector) -> None:
        self._cache[key] = vector
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    async def embed(self, text: str) -> Vector:
        hit = self.cached(text)
        if hit is not None:
            self.hits += 1
            return hit
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Vector] = loop.create_future()
        self._pending.append((text_key(text), text, future))
        if len(self._pending) >= self.max_items:
            self._flush()
        elif self._timer is None:
            self._timer = loop.call_later(self.max_wait_s, self._flush)
        return await future

    def _flush(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        batch, self._pending = self._pending, []
        if batch:
            asyncio.get_running_loop().create_task(self._run(batch))

    async def _run(self, batch: list[tuple[str, str, asyncio.Future[Vector]]]) -> None:
        loop = asyncio.get_running_loop()
        texts = [text for _, text, _ in batch]
        self.batches += 1
        try:
            rows = await loop.run_in_executor(self._pool, self.embedder.embed, texts)
        except Exception as exc:  # every waiter in the batch gets the embedder's failure
            for _, _, future in batch:
                if not future.done():
                    future.set_exception(exc)
            return
        for (key, _, future), row in zip(batch, rows, strict=True):
            self._store(key, row)
            if not future.done():
                future.set_result(row)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
