"""Run independent work chunks in spawned worker processes without hanging on a crash."""

from __future__ import annotations

import logging
import multiprocessing as mp
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)


def run_chunks(fn: Callable[[Any], Any], payloads: Sequence[Any], num_workers: int) -> list[tuple[Any, Any, BaseException | None]]:
    """Call ``fn(payload)`` for every payload; returns ``(payload, result, error)`` per payload.

    With ``num_workers > 1`` each call runs in a fresh *spawned* process
    (EGL / MuJoCo contexts are not fork-safe). If a worker raises or dies
    (segfault, OOM kill), its payload is reported with the error and the other
    payloads still complete -- unlike ``multiprocessing.Pool.imap``, which waits
    forever for a result from a dead worker.
    """
    if num_workers <= 1 or len(payloads) <= 1:
        out = []
        for p in payloads:
            try:
                out.append((p, fn(p), None))
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                logger.exception("chunk failed")
                out.append((p, None, exc))
        return out

    from concurrent.futures import ProcessPoolExecutor, as_completed

    out = []
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=mp.get_context("spawn")) as ex:
        futures = {ex.submit(fn, p): p for p in payloads}
        for fut in as_completed(futures):
            p = futures[fut]
            try:
                out.append((p, fut.result(), None))
            except BaseException as exc:  # BrokenProcessPool, worker exceptions
                logger.error("worker chunk failed: %r", exc)
                out.append((p, None, exc))
    return out
