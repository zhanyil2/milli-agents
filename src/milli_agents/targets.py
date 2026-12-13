"""Compute targets: where a round's job runs. One interface, `submit`, `status`, `logs`, `stop`
and `fetch`, over the job contract of `milli_rl.job`: a folder in, its `out` back.

Built: `local`, the job as a subprocess in this Python environment (started by `subprocess`,
which never forks the running program). The others (`docker`, `milli`, `aws`, `azure`, `gcp`)
come in later steps of the plan, and naming one refuses the round with the step that builds it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

LATER = {
    "docker": "RL-20",
    "milli": "RL-14",
    "aws": "RL-21",
    "azure": "RL-22",
    "gcp": "RL-23",
}


class TargetError(ValueError):
    """What a target cannot do, said in words."""


@dataclass
class Job:
    """A submitted job: its folder, and whatever the target needs to follow it."""

    folder: Path
    target: str
    process: subprocess.Popen | None = field(default=None, repr=False)
    stopped: bool = False


class Target(Protocol):
    """Where a job runs. `status` says running, done, failed or stopped; `fetch` gives the folder
    of what a finished job wrote. The controller asks `status` until the job ends."""

    name: str

    def submit(self, folder: Path) -> Job: ...
    def status(self, job: Job) -> str: ...
    def logs(self, job: Job) -> str: ...
    def stop(self, job: Job) -> None: ...
    def fetch(self, job: Job) -> Path: ...


class Local:
    """The job as a subprocess of this Python, its output in `job.log` beside `job.json`."""

    name = "local"

    def __init__(self, python: str | None = None):
        self.python = python or sys.executable

    def command(self, folder: Path) -> list[str]:
        return [self.python, "-m", "milli_rl.job", str(folder)]

    def submit(self, folder: Path) -> Job:
        folder = Path(folder).resolve()
        if not (folder / "job.json").is_file():
            raise TargetError(f"{folder} holds no job.json")
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        if env.get("PYTHONPATH"):  # the job runs in its own folder: a relative entry would lead elsewhere
            env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in env["PYTHONPATH"].split(os.pathsep) if p)
        with open(folder / "job.log", "wb") as log:
            process = subprocess.Popen(
                self.command(folder),
                cwd=folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
            )
        return Job(folder, self.name, process)

    def wait(self, job: Job, timeout: float | None = None) -> str:
        """Wait for the job to end (at most `timeout` seconds), and say how it ended."""
        try:
            job.process.wait(timeout)
        except subprocess.TimeoutExpired:
            pass
        return self.status(job)

    def status(self, job: Job) -> str:
        if job.process is None or job.process.poll() is None:
            return "running"
        if job.stopped:
            return "stopped"
        if job.process.returncode == 0 and (job.folder / "out" / "blocks.json").is_file():
            return "done"
        return "failed"

    def logs(self, job: Job) -> str:
        path = job.folder / "job.log"
        return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""

    def stop(self, job: Job) -> None:
        if job.process is not None and job.process.poll() is None:
            job.stopped = True
            job.process.terminate()
            try:
                job.process.wait(30)
            except subprocess.TimeoutExpired:
                job.process.kill()
                job.process.wait()

    def fetch(self, job: Job) -> Path:
        if self.status(job) != "done":
            raise TargetError(f"the job in {job.folder} has not finished: it is {self.status(job)}")
        return job.folder / "out"


def target(name: str) -> Local:
    """The target named `name`, or a TargetError naming the step that builds it."""
    if name == "local":
        return Local()
    if name in LATER:
        raise TargetError(f"the {name} target comes with step {LATER[name]} of the plan: train on local for now")
    raise TargetError(f"there is no target {name!r}")
