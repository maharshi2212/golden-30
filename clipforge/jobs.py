"""Thread-safe job state with a tiny bit of disk persistence.

Jobs live in memory while the server is running and are mirrored to
`data/jobs/<id>/job.json` so a page refresh (or a server restart between
clips) does not lose finished results. Media files sit next to the JSON.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import secrets
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings
from .errors import ClipError, JobNotFound
from .utils import parse_utc, utc_now

log = logging.getLogger(__name__)

_JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")
SOURCE_PATTERNS = ("source.*",)


class JobManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._jobs: dict[str, dict] = {}
        self._lock = threading.RLock()
        self.settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._cleanup_old_jobs()
        self._load_jobs()

    # -- paths ---------------------------------------------------------------

    def job_dir(self, job_id: str) -> Path:
        if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
            raise JobNotFound()
        return self.settings.jobs_dir / job_id

    def has_source(self, job_id: str) -> bool:
        try:
            directory = self.job_dir(job_id)
        except JobNotFound:
            return False
        return any(path.is_file() for pattern in SOURCE_PATTERNS for path in directory.glob(pattern))

    # -- lifecycle -----------------------------------------------------------

    def _cleanup_old_jobs(self) -> None:
        """Remove job directories older than the retention window."""
        cutoff = datetime.now(timezone.utc).timestamp() - self.settings.cleanup_hours * 3600
        try:
            directories = [path for path in self.settings.jobs_dir.iterdir() if path.is_dir()]
        except OSError:
            return
        for directory in directories:
            job_file = directory / "job.json"
            try:
                if job_file.is_file():
                    data = json.loads(job_file.read_text(encoding="utf-8"))
                    created = parse_utc(data.get("createdAt"))
                    age_base = created.timestamp() if created else job_file.stat().st_mtime
                else:
                    age_base = job_file.stat().st_mtime if job_file.exists() else directory.stat().st_mtime
            except (OSError, ValueError, TypeError):
                age_base = directory.stat().st_mtime if directory.exists() else 0
            if age_base < cutoff:
                shutil.rmtree(directory, ignore_errors=True)

    def _load_jobs(self) -> None:
        """Reload finished jobs, and fail any that were interrupted by a restart."""
        try:
            directories = [path for path in self.settings.jobs_dir.iterdir() if path.is_dir()]
        except OSError:
            return
        for directory in directories:
            job_file = directory / "job.json"
            if not job_file.is_file() or not _JOB_ID_RE.match(directory.name):
                continue
            try:
                data = json.loads(job_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                log.warning("Skipping unreadable job file: %s", job_file)
                continue
            if not isinstance(data, dict) or data.get("id") != directory.name:
                continue
            if data.get("status") in {"queued", "processing"}:
                data["status"] = "error"
                data["stage"] = "error"
                data["error"] = {
                    "message": "The server restarted before this clip finished. Please try again.",
                    "code": "interrupted",
                }
                data["message"] = data["error"]["message"]
                data["updatedAt"] = utc_now()
                self._write_job_file(directory, data)
            self._jobs[directory.name] = data

    def _persist(self, job: dict) -> None:
        directory = self.settings.jobs_dir / job["id"]
        try:
            directory.mkdir(parents=True, exist_ok=True)
            self._write_job_file(directory, job)
        except OSError as exc:
            log.warning("Could not persist job %s: %s", job.get("id"), exc)

    @staticmethod
    def _write_job_file(directory: Path, job: dict) -> None:
        job_file = directory / "job.json"
        tmp_file = directory / "job.json.tmp"
        tmp_file.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_file, job_file)

    def create_job(self, url: str, fmt: str, clip_count: int | None = None) -> dict:
        job_id = secrets.token_hex(6)
        now = utc_now()
        count = max(1, min(20, int(clip_count or self.settings.clip_count)))
        job = {
            "id": job_id,
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "message": "Queued. Getting ready to fetch your video…",
            "createdAt": now,
            "updatedAt": now,
            "url": url,
            "format": fmt,
            "clipCount": count,
            "source": None,
            "clip": None,
            "alternatives": [],
            "analysis": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._persist(job)
        return self.get_public(job_id)

    def update(self, job_id: str, **fields) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.update(fields)
            job["updatedAt"] = utc_now()
            self._persist(job)
            return copy.deepcopy(job)

    def finish(self, job_id: str, *, clip: dict, alternatives: list[dict], analysis: dict) -> dict | None:
        return self.update(
            job_id,
            status="done",
            stage="done",
            progress=100,
            message="Your clips are ready.",
            clip=clip,
            alternatives=alternatives,
            analysis=analysis,
            error=None,
        )

    def fail(self, job_id: str, *, message: str, code: str = "error") -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.update(
                status="error",
                stage="error",
                message=message,
                error={"message": message, "code": code},
                updatedAt=utc_now(),
            )
            self._persist(job)
            return copy.deepcopy(job)

    # -- reads ---------------------------------------------------------------

    def _public_copy(self, job: dict) -> dict:
        public = copy.deepcopy(job)
        public["sourceAvailable"] = self.has_source(public["id"])
        return public

    def get_public(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFound()
            return self._public_copy(job)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job else None

    def active_count(self) -> int:
        """Number of jobs that are still queued or being processed."""
        with self._lock:
            return sum(1 for job in self._jobs.values() if job.get("status") in {"queued", "processing"})

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFound()
            if job.get("status") in {"queued", "processing"}:
                raise ClipError(
                    "This clip is still being made. Wait for it to finish before deleting it.",
                    code="job_busy",
                    status=409,
                )
            directory = self.job_dir(job_id)
            self._jobs.pop(job_id, None)
        shutil.rmtree(directory, ignore_errors=True)

    # -- maintenance ---------------------------------------------------------

    def cleanup_now(self) -> int:
        """Best-effort cleanup useful in tests and long-running sessions."""
        removed = 0
        cutoff = datetime.now(timezone.utc).timestamp() - self.settings.cleanup_hours * 3600
        with self._lock:
            for job_id, job in list(self._jobs.items()):
                if job.get("status") in {"queued", "processing"}:
                    continue
                created = parse_utc(job.get("createdAt"))
                if created and created.timestamp() < cutoff:
                    directory = self.settings.jobs_dir / job_id
                    self._jobs.pop(job_id, None)
                    shutil.rmtree(directory, ignore_errors=True)
                    removed += 1
        return removed
