# SPDX-License-Identifier: GPL-3.0-or-later
"""Run independent CAD engine requests side by side in several Open CASCADE processes.

Python threads do not help here (the GIL, and OCCT keeps its own state per process), so the pool
spreads requests over separate engine processes; shapes travel as BRep text inside the requests.

Two layers:
- `WorkerPool.run()` / `run_detached()` compute a list of independent requests at once.
- `Batch` lets sequential builder code (History rebuild) find its independent requests: while a batch
  collects, an engine call that has no answer yet is recorded and raises `Deferred`; the caller sets
  that step aside, gathers every other independent step, runs the whole wave in parallel and replays
  the waiting steps, which now find their answers.
"""

from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from .engine_worker import EngineWorker

TIMEOUT = 30.0          # seconds for one request in a warm worker, as EngineRequest.wait()
DETACHED_TIMEOUT = 60.0  # one-shot processes also import OCP, as run_engine()


def auto_size():
    """Engine processes to use when the preference is Auto: half the cores, at most four."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


def request_key(text):
    return hashlib.blake2b(text.encode("utf-8"), digest_size=20).digest()


class Failure(ValueError):
    """An engine error kept as a result, raised again where the request is used."""


class WorkerPool:
    """Extra warm engine processes next to the workspace worker, started on first use."""

    def __init__(self):
        self.python = None
        self.helpers = []
        self.homes = OrderedDict()   # request key -> worker that answered it (its result cache has it)

    def resize(self, python, engine, count):
        if python != self.python:
            self.close()
            self.python = python
        for worker in [worker for worker in self.helpers if worker.process.poll() is not None]:
            self.helpers.remove(worker)
            worker.close()
        while len(self.helpers) > count:
            self.helpers.pop().close()
        while len(self.helpers) < count:
            try:
                self.helpers.append(EngineWorker(python, engine))
            except OSError:
                break

    def close(self):
        helpers, self.helpers = self.helpers, []
        for worker in helpers:
            try:
                worker.close()
            except OSError:
                pass
        self.homes.clear()

    @staticmethod
    def ready(worker):
        # A new process takes a moment to import OCP: give it work only once it said it is ready.
        return worker.available() and (worker.path / "ready").is_file()

    def run(self, payloads, main=None):
        """Answer every payload (dicts with deflection already set): results in order, `Failure` for errors."""
        texts = [json.dumps(payload) for payload in payloads]
        keys = [request_key(text) for text in texts]
        results = [None] * len(texts)
        queue = list(range(len(texts)))
        running = {}   # worker -> (index, job)
        workers = ([main] if main is not None else []) + self.helpers
        idle = time.monotonic()
        while queue or running:
            progressed = False
            for worker, (index, job) in list(running.items()):
                if job.ready():
                    try:
                        results[index] = job.result()
                    except ValueError as error:
                        results[index] = Failure(str(error))
                    del running[worker]
                    self.remember(keys[index], worker)
                    progressed = True
                elif time.monotonic() - job.started > TIMEOUT:
                    del running[worker]
                    worker.close()
                    results[index] = Failure("The CAD engine operation exceeded 30 seconds.")
                    progressed = True
            alive = [worker for worker in workers if worker.process.poll() is None]
            stuck = queue and not running and time.monotonic() - idle > TIMEOUT
            if queue and (not alive or stuck):
                # Every process died (or none got ready): finish the rest one by one in fresh processes.
                for index, result in zip(queue, run_detached(self.python, None, [payloads[i] for i in queue], 1)):
                    results[index] = result
                break
            for worker in alive:
                if not queue or worker in running or not self.ready(worker):
                    continue
                # Prefer a request this worker answered before: its result cache returns it at once.
                index = next((i for i in queue if self.homes.get(keys[i]) is worker), queue[0])
                queue.remove(index)
                try:
                    running[worker] = index, worker.start(payloads[index])
                except OSError as error:
                    results[index] = Failure(str(error))
                progressed = True
            if progressed:
                idle = time.monotonic()
            else:
                time.sleep(0.004)
        return results

    def remember(self, key, worker):
        self.homes[key] = worker
        self.homes.move_to_end(key)
        while len(self.homes) > 4096:
            self.homes.popitem(last=False)


def run_detached(python, engine, payloads, limit):
    """Answer payloads in one-shot engine processes, up to `limit` at once (background mode, no workspace)."""
    from . import ENGINE

    engine = engine or ENGINE
    results = [None] * len(payloads)
    queue = list(range(len(payloads)))
    running = []   # (index, process, folder, started)
    try:
        while queue or running:
            while queue and len(running) < max(1, limit):
                index = queue.pop(0)
                folder = TemporaryDirectory(prefix="blender-cad-")
                work = Path(folder.name)
                (work / "request.json").write_text(json.dumps(payloads[index]), encoding="utf-8")
                try:
                    process = subprocess.Popen(
                        [str(python), "-I", str(engine), "request.json", "response.json"], cwd=work,
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except OSError as error:
                    folder.cleanup()
                    results[index] = Failure(str(error))
                    continue
                running.append((index, process, folder, time.monotonic()))
            progressed = False
            for entry in list(running):
                index, process, folder, started = entry
                code = process.poll()
                if code is None and time.monotonic() - started < DETACHED_TIMEOUT:
                    continue
                if code is None:
                    process.kill()
                    process.wait()
                running.remove(entry)
                progressed = True
                response = Path(folder.name) / "response.json"
                try:
                    stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
                    if code or not response.is_file():
                        detail = stderr.strip().splitlines()
                        suffix = f" {detail[-1]}" if detail else ""
                        results[index] = Failure(f"CAD engine exited with code {code}.{suffix}")
                    else:
                        result = json.loads(response.read_text(encoding="utf-8"))
                        results[index] = Failure(result["error"]) if "error" in result else result
                finally:
                    if process.stderr:
                        process.stderr.close()
                    folder.cleanup()
            if not progressed:
                time.sleep(0.004)
    finally:
        for _, process, folder, _ in running:
            process.kill()
            process.wait()
            folder.cleanup()
    return results


class Deferred(BaseException):
    """Raised by an engine call inside a collecting batch: the answer comes with the next wave.

    BaseException, so builder code catching ordinary errors lets it through to the scheduler.
    """


class Batch:
    def __init__(self):
        self.results = {}          # request key -> result dict or Failure
        self.wanted = OrderedDict()  # request key -> payload, asked for in this wave
        self.collecting = True
        self.waves = 0
        self.parallel = 0          # requests computed side by side, for the timing report

    def answer(self, payload):
        """The answer for `payload`, or raise Deferred after noting it (None when not collecting)."""
        key = request_key(json.dumps(payload))
        if key in self.results:
            result = self.results[key]
            if isinstance(result, Failure):
                raise Failure(str(result))
            return dict(result)   # a builder may add keys to its result: keep the stored one clean
        if not self.collecting:
            return None
        self.wanted[key] = payload
        raise Deferred()

    def compute(self, run_many):
        keys, payloads = list(self.wanted), list(self.wanted.values())
        self.wanted.clear()
        self.waves += 1
        self.parallel = max(self.parallel, len(payloads))
        for key, result in zip(keys, run_many(payloads), strict=True):
            self.results[key] = result


_active = None


def active():
    return _active


@contextmanager
def collecting(batch):
    global _active
    previous, _active = _active, batch
    try:
        yield batch
    finally:
        _active = previous


@contextmanager
def immediate():
    """Engine calls inside run at once: for steps with side effects that cannot be replayed."""
    batch = _active
    if batch is None:
        yield
        return
    previous, batch.collecting = batch.collecting, False
    try:
        yield
    finally:
        batch.collecting = previous
