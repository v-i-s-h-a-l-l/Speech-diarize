"""Runs one recording at a time in the background, so the API always answers straight away."""
import logging
import queue
import threading
import uuid
from dataclasses import dataclass

import numpy as np

from diarize_runtime import SR

MAX_WAITING = 10        # recordings allowed in the queue
MAX_KEPT = 100          # finished results kept in memory

log = logging.getLogger("uvicorn.error")


class Busy(Exception):
    pass


@dataclass
class Job:
    id: str
    audio: np.ndarray | None
    seconds: float
    status: str = "queued"              # queued -> processing -> done or failed
    progress: float = 0.0
    message: str = "Waiting to start"
    segments: list | None = None


class Jobs:
    def __init__(self, load_diarizer):
        self.load_diarizer = load_diarizer
        self.diarizer = None            # set once the models are loaded
        self.problem = None
        self.jobs = {}                  # oldest first
        self.waiting = queue.Queue(MAX_WAITING)
        threading.Thread(target=self.work, daemon=True).start()

    @property
    def ready(self):
        return self.diarizer is not None

    def add(self, audio):
        job = Job(uuid.uuid4().hex[:12], audio, round(len(audio) / SR, 2))
        self.jobs[job.id] = job
        try:
            self.waiting.put_nowait(job)
        except queue.Full:
            del self.jobs[job.id]
            raise Busy from None
        self.forget_old()
        return job

    def forget_old(self):
        finished = [j.id for j in list(self.jobs.values()) if j.status in ("done", "failed")]
        for job_id in finished[:max(0, len(self.jobs) - MAX_KEPT)]:
            del self.jobs[job_id]

    def work(self):
        try:
            self.diarizer = self.load_diarizer()
            log.info("Models loaded")
        except Exception as problem:
            self.problem = str(problem)
            log.exception("The models could not be loaded")
            return
        while True:
            self.process(self.waiting.get())

    def process(self, job):
        def progress(share):            # finding speech is quick; nearly all the time goes on the voices
            job.progress = round(0.1 + 0.85 * share, 3)
            job.message = "Comparing voices"

        job.status, job.progress, job.message = "processing", 0.03, "Finding speech"
        try:
            segments = self.diarizer(job.audio, progress=progress)
            job.segments, job.progress, job.message, job.status = segments, 1.0, "Finished", "done"
        except Exception:
            log.exception("Job %s failed", job.id)
            job.message, job.status = "Something went wrong while processing this recording. Try it again.", "failed"
        finally:
            job.audio = None            # recordings are never kept
