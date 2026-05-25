"""Abstract base class for all ASR model wrappers."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass
class ASRResult:
    model_name: str
    file_id: str
    file_path: str
    transcript: str
    confidence: Optional[float] = None
    latency_ms: Optional[float] = None        # total end-to-end ms
    ttfb_ms: Optional[float] = None           # time-to-first-byte (streaming only)
    detected_language: Optional[str] = None
    error: Optional[str] = None
    raw_response: Optional[dict] = field(default=None, repr=False)


class BaseASR(ABC):
    name: str = "base"

    @abstractmethod
    def transcribe(self, file_path: str, file_id: str = "") -> ASRResult:
        """Transcribe a single audio file."""
        ...

    def transcribe_batch(self, samples: list[dict]) -> list[ASRResult]:
        results = []
        for s in samples:
            r = self.transcribe(s["path"], s["id"])
            results.append(r)
        return results
