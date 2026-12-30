"""Environment-driven settings for Golden 30."""

from __future__ import annotations

import base64
import binascii
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent


def _int_env(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, default)).strip())
    except (TypeError, ValueError):
        return default


def _choice_env(name: str, default: str, choices: set[str]) -> str:
    value = str(os.getenv(name, default)).strip().lower()
    return value if value in choices else default


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    data_dir: Path
    jobs_dir: Path
    host: str = "127.0.0.1"
    port: int = 3000
    open_browser: bool = False
    max_video_minutes: int = 300
    max_video_height: int = 2160
    max_download_mb: int = 1500
    cleanup_hours: int = 24
    max_workers: int = 1
    clip_seconds: float = 30.0
    clip_count: int = 6

    # Clip output and rendering. Small servers need a lower height, one clip
    # at a time, and the speech model freed before cutting.
    clip_height: int = 2160
    render_workers: int = 3
    release_whisper: bool = False

    # Transcription: auto = Groq when a key is present, otherwise local Whisper.
    transcriber: str = "auto"  # auto | groq | local | off
    groq_api_key: str = ""
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_whisper_model: str = "whisper-large-v3-turbo"
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # Highlight ranking: auto = LLM when a Groq/OpenAI-compatible key is present.
    selector: str = "auto"  # auto | llm | heuristic
    groq_model: str = "openai/gpt-oss-20b"
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_model: str = ""

    # Optional extra: Netscape-format cookies file for login-required videos.
    cookies_file: str = ""

    # Abuse protection.
    allowed_hosts: tuple[str, ...] = ()
    rate_limit_clips: int = 20
    rate_limit_window_seconds: int = 600
    rate_limit_api: int = 240
    max_active_jobs: int = 12

    @property
    def max_duration_seconds(self) -> float:
        return float(self.max_video_minutes * 60)

    @property
    def max_download_bytes(self) -> int:
        return int(self.max_download_mb * 1024 * 1024)

    @property
    def effective_transcriber(self) -> str:
        if self.transcriber == "auto":
            return "groq" if self.groq_api_key else "local"
        return self.transcriber

    @property
    def llm_key(self) -> str:
        return self.llm_api_key or self.groq_api_key

    @property
    def effective_llm_base_url(self) -> str:
        base = (self.llm_base_url or self.groq_base_url).rstrip("/")
        return base

    @property
    def effective_llm_model(self) -> str:
        return self.llm_model or self.groq_model

    @property
    def effective_selector(self) -> str:
        if self.selector == "auto":
            return "llm" if self.llm_key else "heuristic"
        return self.selector

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> "Settings":
        root = Path(base_dir or BASE_DIR).resolve()
        load_dotenv(root / ".env", override=False)
        data_dir = Path(os.getenv("DATA_DIR", str(root / "data"))).expanduser()
        if not data_dir.is_absolute():
            data_dir = root / data_dir
        jobs_dir = data_dir / "jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        # YouTube cookies can be given as a base64 env var on hosts that do
        # not keep files across restarts.
        cookies_file = os.getenv("YTDLP_COOKIES_FILE", "").strip()
        cookies_b64 = os.getenv("YTDLP_COOKIES_B64", "").strip()
        if not cookies_file and cookies_b64:
            try:
                cookie_path = data_dir / "cookies.txt"
                cookie_path.write_bytes(base64.b64decode(cookies_b64))
                cookies_file = str(cookie_path)
            except (binascii.Error, OSError, ValueError):
                cookies_file = ""
        return cls(
            base_dir=root,
            data_dir=data_dir,
            jobs_dir=jobs_dir,
            host=os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=_int_env("PORT", 3000),
            open_browser=os.getenv("OPEN_BROWSER", "").strip().lower() in {"1", "true", "yes", "on"},
            max_video_minutes=max(1, _int_env("MAX_VIDEO_MINUTES", 300)),
            max_video_height=max(360, min(2160, _int_env("MAX_VIDEO_HEIGHT", 2160))),
            max_download_mb=max(50, _int_env("MAX_DOWNLOAD_MB", 1500)),
            cleanup_hours=max(1, _int_env("CLEANUP_HOURS", 24)),
            max_workers=max(1, min(4, _int_env("MAX_WORKERS", 1))),
            clip_count=max(1, min(20, _int_env("CLIP_COUNT", 6))),
            clip_height=max(360, min(2160, _int_env("CLIP_HEIGHT", 2160))),
            render_workers=max(1, min(3, _int_env("RENDER_WORKERS", 3))),
            release_whisper=os.getenv("RELEASE_WHISPER", "").strip().lower() in {"1", "true", "yes", "on"},
            transcriber=_choice_env("TRANSCRIBER", "auto", {"auto", "groq", "local", "off"}),
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip().rstrip("/"),
            groq_whisper_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip(),
            whisper_model=os.getenv("WHISPER_MODEL", "base").strip() or "base",
            whisper_device=os.getenv("WHISPER_DEVICE", "cpu").strip() or "cpu",
            whisper_compute_type=os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip() or "int8",
            selector=_choice_env("SELECTOR", "auto", {"auto", "llm", "heuristic"}),
            groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b",
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_base_url=os.getenv("LLM_BASE_URL", "").strip().rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "").strip(),
            cookies_file=cookies_file,
            allowed_hosts=tuple(
                host.strip().lower()
                for host in os.getenv("ALLOWED_HOSTS", "").split(",")
                if host.strip()
            ),
            rate_limit_clips=max(1, _int_env("RATE_LIMIT_CLIPS", 20)),
            rate_limit_window_seconds=max(60, _int_env("RATE_LIMIT_WINDOW", 600)),
            rate_limit_api=max(10, _int_env("RATE_LIMIT_API", 240)),
            max_active_jobs=max(1, _int_env("MAX_ACTIVE_JOBS", 12)),
        )
