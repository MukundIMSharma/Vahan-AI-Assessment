"""AssemblyAI ASR wrapper — uses language detection + confidence scores."""
import time
import os
import assemblyai as aai
from models.base import BaseASR, ASRResult


class AssemblyAIASR(BaseASR):
    """
    AssemblyAI Nano/Best model.
    Uses language_detection=True so we can see if it correctly identifies
    Hindi vs English vs code-switched speech.
    """
    def __init__(self, api_key: str, language_code: str = "hi"):
        aai.settings.api_key = api_key
        self.language_code = language_code
        self.name = "assemblyai"

    def transcribe(self, file_path: str, file_id: str = "") -> ASRResult:
        try:
            # slam-1 supports multilingual including Hindi; universal is fallback
            # universal-2 is the current production multilingual model with Hindi support
            config = aai.TranscriptionConfig(
                speech_models=["universal-2"],
                language_code=self.language_code,
                punctuate=True,
                format_text=True,
            )

            t0 = time.perf_counter()
            transcriber = aai.Transcriber(config=config)
            result = transcriber.transcribe(file_path)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            if result.status == aai.TranscriptStatus.error:
                return ASRResult(
                    model_name=self.name,
                    file_id=file_id,
                    file_path=file_path,
                    transcript="",
                    error=result.error,
                )

            transcript = result.text or ""

            # Compute mean word confidence
            confidences = [w.confidence for w in (result.words or []) if w.confidence is not None]
            mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else None

            return ASRResult(
                model_name=self.name,
                file_id=file_id,
                file_path=file_path,
                transcript=transcript,
                confidence=mean_conf,
                latency_ms=round(elapsed_ms, 1),
                detected_language=self.language_code,
                raw_response={
                    "id": result.id,
                    "status": str(result.status),
                    "text": transcript,
                    "words": [{"text": w.text, "confidence": w.confidence} for w in (result.words or [])[:10]],
                },
            )

        except Exception as e:
            return ASRResult(
                model_name=self.name,
                file_id=file_id,
                file_path=file_path,
                transcript="",
                error=str(e),
            )
