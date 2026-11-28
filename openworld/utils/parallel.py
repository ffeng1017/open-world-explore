"""Run independent work chunks in spawned worker processes without hanging on a crash.

Each chunk runs in its own *spawned* process (EGL / MuJoCo contexts are not
fork-safe), at most ``num_workers`` at a time. A worker that raises or dies
(segfault, SIGABRT in the renderer, OOM kill) only fails its own chunk; the
other chunks keep running. (``concurrent.futures.ProcessPoolExecutor`` instead
marks the whole pool broken when one worker dies: every pending chunk, and
running ones too, fail with ``BrokenProcessPool``; measured with 4 chunks on 2
workers, all 4 failed.) Workers watch their parent and exit within ~0.5 s when it dies, so a
killed collector does not leave workers running whole chunks and writing
episodes after the dataset lock is gone.

Inside a chunk, ``report_progress(obj)`` sends picklable records to the parent
as they happen; when the worker later dies they are attached to the error
(``err.progress``), so the caller knows which part of the chunk finished.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import signal
import threading
import time
import traceback
from multiprocessing.connection import wait as _wait
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

#: exit code of a worker whose parent died
EXIT_PARENT_DIED = 75
#: how often workers check that their parent is alive (s)
WATCHDOG_INTERVAL_S = 0.5
#: how long a worker that already returned its result may take to exit before it is killed (s)
EXIT_GRACE_S = 30.0


class ChunkError(RuntimeError):
    """``fn(payload)`` raised inside a worker; the message holds the remote traceback."""

    def __init__(self, msg: str, progress: list | None = None) -> None:
        super().__init__(msg)
        self.progress = list(progress or [])


class WorkerDied(RuntimeError):
    """A worker process exited without returning a result (crash, kill)."""

    def __init__(self, msg: str, exitcode: int | None = None, progress: list | None = None) -> None:
        super().__init__(msg)
        self.exitcode = exitcode
        self.progress = list(progress or [])


_progress_conn = None


class _ListSink:
    """In-process stand-in for the worker pipe: collects ``report_progress`` records."""

    def __init__(self) -> None:
        self.items: list = []

    def send(self, msg) -> None:
        self.items.append(msg[1])


def report_progress(obj: Any) -> None:
    """Send a picklable record from inside ``fn`` to the parent (in-process: kept for the error's ``progress``)."""
    conn = _progress_conn
    if conn is not None:
        conn.send(("progress", obj))


def start_parent_watchdog(parent_pid: int | None = None, interval: float = WATCHDOG_INTERVAL_S) -> threading.Thread:
    """Daemon thread that ``os._exit``\\ s this process once its parent is gone (re-parented)."""
    parent = os.getppid() if parent_pid is None else int(parent_pid)

    def _watch() -> None:
        while True:
            if os.getppid() != parent:
                os._exit(EXIT_PARENT_DIED)
            time.sleep(interval)

    t = threading.Thread(target=_watch, name="parent-watchdog", daemon=True)
    t.start()
    return t


def _child_main(fn: Callable[[Any], Any], payload: Any, conn, parent_pid: int) -> None:
    global _progress_conn
    start_parent_watchdog(parent_pid)
    _progress_conn = conn
    try:
        try:
            msg = ("result", fn(payload))
        except BaseException as exc:  # noqa: BLE001 - reported to the parent
            msg = ("error", f"{exc!r}\n{traceback.format_exc()}")
        try:
            conn.send(msg)
        except Exception as exc:  # e.g. an unpicklable result
            conn.send(("error", f"could not send the chunk result to the parent: {exc!r}"))
    finally:
        _progress_conn = None
        conn.close()


def _describe_exit(code: int | None) -> str:
    if code is None:
        return "unknown exit status"
    if code < 0:
        try:
            return f"signal {signal.Signals(-code).name}"
        except ValueError:
            return f"signal {-code}"
    if code == EXIT_PARENT_DIED:
        return "exit code 75 (parent died)"
    return f"exit code {code}"


def run_chunks(
    fn: Callable[[Any], Any],
    payloads: Sequence[Any],
    num_workers: int,
    in_process: bool | None = None,
) -> list[tuple[Any, Any, BaseException | None]]:
    """Call ``fn(payload)`` for every payload; returns ``(payload, result, error)`` per payload.

    ``in_process=None`` runs in this process when ``num_workers <= 1`` or there
    is a single payload, otherwise one spawned process per payload (at most
    ``num_workers`` at once); ``False`` always uses worker processes (so a
    crash cannot take the caller down), ``True`` never does. Errors are the
    exception raised in-process, :class:`ChunkError` (raised in a worker) or
    :class:`WorkerDied`; all carry ``progress`` (see :func:`report_progress`;
    in-process it is set on the raised exception). Results come back in
    completion order.
    """
    global _progress_conn
    if in_process is None:
        in_process = num_workers <= 1 or len(payloads) <= 1
    if in_process:
        out = []
        for p in payloads:
            sink, prev = _ListSink(), _progress_conn
            _progress_conn = sink
            try:
                out.append((p, fn(p), None))
            except Exception as exc:  # noqa: BLE001 - reported to the caller
                logger.exception("chunk failed")
                try:
                    exc.progress = list(sink.items)  # what finished before the error, as in worker mode
                except Exception:  # noqa: BLE001 - exceptions that refuse new attributes
                    pass
                out.append((p, None, exc))
            finally:
                _progress_conn = prev
        return out

    ctx = mp.get_context("spawn")
    pending = list(range(len(payloads)))
    running: dict[int, dict[str, Any]] = {}
    exiting: list[tuple[Any, float]] = []  # (process, deadline) of workers that returned their result
    out: list[tuple[Any, Any, BaseException | None]] = []
    try:
        while pending or running:
            while pending and len(running) < max(1, int(num_workers)):
                i = pending.pop(0)
                rd, wr = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_child_main, args=(fn, payloads[i], wr, os.getpid()),
                                   name=f"run_chunks-{i}")
                proc.start()
                wr.close()
                running[i] = {"proc": proc, "conn": rd, "progress": [], "eof": False}
            waitables = []
            for w in running.values():
                waitables.append(w["proc"].sentinel)
                if not w["eof"]:
                    waitables.append(w["conn"])
            _wait(waitables, timeout=5.0)
            for i in list(running):
                w = running[i]
                proc, conn, final = w["proc"], w["conn"], None
                try:
                    while not w["eof"] and conn.poll():
                        kind, val = conn.recv()
                        if kind == "progress":
                            w["progress"].append(val)
                        else:
                            final = (kind, val)
                            break
                except (EOFError, OSError):
                    w["eof"] = True
                if final is not None:
                    conn.close()
                    del running[i]
                    exiting.append((proc, time.monotonic() + EXIT_GRACE_S))
                    if final[0] == "result":
                        out.append((payloads[i], final[1], None))
                    else:
                        logger.error("worker chunk %d failed: %s", i, final[1])
                        out.append((payloads[i], None, ChunkError(final[1], w["progress"])))
                elif not proc.is_alive():
                    proc.join()
                    conn.close()
                    del running[i]
                    err = WorkerDied(f"worker for chunk {i} died ({_describe_exit(proc.exitcode)})",
                                     proc.exitcode, w["progress"])
                    logger.error("%s", err)
                    out.append((payloads[i], None, err))
            now = time.monotonic()
            still = []
            for proc, deadline in exiting:
                if proc.is_alive() and now > deadline:
                    logger.warning("worker pid %s returned its result but did not exit; killing it", proc.pid)
                    proc.kill()
                if proc.is_alive():
                    still.append((proc, deadline))
                else:
                    proc.join()
            exiting = still
        for proc, deadline in exiting:
            proc.join(timeout=max(0.0, deadline - time.monotonic()))
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
    finally:
        # only reached with workers left on an exception in the parent (e.g. KeyboardInterrupt)
        for w in running.values():
            if w["proc"].is_alive():
                w["proc"].kill()
            w["proc"].join(timeout=5)
            w["conn"].close()
    return out
