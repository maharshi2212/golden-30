"""Error types shared across the pipeline."""


class ClipError(Exception):
    """An error with a message that is safe and useful to show to the user."""

    def __init__(self, message: str, *, code: str = "clip_error", status: int = 400, detail: str | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
        self.detail = detail


class JobNotFound(ClipError):
    def __init__(self) -> None:
        super().__init__("That clip no longer exists. It may have been cleaned up.", code="not_found", status=404)


class TranscriptionError(ClipError):
    """Raised when a transcriber fails. The pipeline may decide to fall back."""

    def __init__(self, message: str, *, code: str = "transcription_failed", detail: str | None = None):
        super().__init__(message, code=code, status=502, detail=detail)


class SelectionError(ClipError):
    """Raised when AI ranking fails. The pipeline falls back to the signal scorer."""

    def __init__(self, message: str, *, code: str = "selection_failed", detail: str | None = None):
        super().__init__(message, code=code, status=502, detail=detail)
