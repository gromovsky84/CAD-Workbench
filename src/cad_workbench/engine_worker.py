# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep one local Open CASCADE process warm while a CAD workspace is open."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time


class EngineWorker:
    def __init__(self, python, engine):
        self.python = python
        self.folder = TemporaryDirectory(prefix="blender-cad-worker-", ignore_cleanup_errors=True)
        self.path = Path(self.folder.name)
        self.response = self.path / "response.json"
        self.job = None
        try:
            self.process = subprocess.Popen(
                [str(python), "-I", str(engine), "--worker"], cwd=self.path,
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            self.folder.cleanup()
            raise

    def available(self):
        if self.process.poll() is not None:
            return False
        if self.job is not None and self.job.abandoned and self.response.is_file():
            self.response.unlink()
            self.job = None
        if self.job is not None and time.monotonic() - self.job.started > 30:
            self.close()
            return False
        return self.job is None

    def settle(self, seconds):
        """Wait up to `seconds` for a computation nobody needs any more: OK pressed while an older preview is still
        running would otherwise start a second engine process, which loads for longer than that preview takes."""
        until = time.monotonic() + seconds
        while (self.job is not None and self.job.abandoned and not self.job.ready()
               and time.monotonic() < until):
            time.sleep(0.004)

    def start(self, request):
        staged = self.path / "request.tmp"
        staged.write_text(json.dumps(request), encoding="utf-8")
        for attempt in range(100):
            try:
                staged.replace(self.path / "request.json")
                break
            except PermissionError:
                # The engine may still hold the previous request open for a moment on Windows.
                if attempt == 99:
                    raise
                time.sleep(0.01)
        self.job = EngineRequest(self)
        return self.job

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=2)
        self.process.stdin.close()
        self.folder.cleanup()


class EngineRequest:
    def __init__(self, worker):
        self.worker = worker
        self.started = time.monotonic()
        self.abandoned = False
        self.answered = False

    def ready(self):
        worker = self.worker
        return worker.response.is_file() or worker.process.poll() is not None

    def result(self):
        worker = self.worker
        if worker.job is not self:
            raise ValueError("The CAD engine request is no longer active.")
        try:
            if not worker.response.is_file():
                raise ValueError("The CAD engine stopped during the operation.")
            result = json.loads(worker.response.read_text(encoding="utf-8"))
            self.answered = True
            if "error" in result:
                raise ValueError(result["error"])
            return result
        finally:
            worker.response.unlink(missing_ok=True)
            worker.job = None

    def cancel(self):
        worker = self.worker
        if worker.job is self:
            if self.ready():
                self.abandoned = True
            else:
                worker.close()

    def wait(self):
        while not self.ready():
            if time.monotonic() - self.started > 30:
                self.worker.close()
                raise ValueError("The CAD engine operation exceeded 30 seconds.")
            time.sleep(0.008)
        return self.result()
