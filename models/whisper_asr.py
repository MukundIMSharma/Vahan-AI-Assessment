"""Faster-Whisper local ASR wrapper — runs on CPU via CTranslate2."""
import time
from faster_whisper import WhisperModel
from models.base import BaseASR, ASRResult


class WhisperASR(BaseASR):
    """
    Uses faster-whisper (CTranslate2 quantized) for local CPU inference.
    Model size tradeoff:
      - 'base'   : ~74M params, fast on CPU, decent Hindi
      - 'medium' : ~307M params, ~3–4x slower, significantly better on Hinglish
      - 'large-v3': best quality, requires GPU or Colab
    """
    def __init__(self, model_size: str = "medium", device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self.name = f"whisper_{model_size}"

    def transcribe(self, file_path: str, file_id: str = "") -> ASRResult:
        try:
            t0 = time.perf_counter()
            segments, info = self.model.transcribe(
                file_path,
                language="hi",          # hint — will still handle Hinglish
                beam_size=5,
                best_of=5,
                temperature=0.0,        # greedy, more consistent
                vad_filter=True,        # removes silence
                vad_parameters={"min_silence_duration_ms": 300},
            )
            text_parts = []
            seg_confs = []
            for seg in segments:
                text_parts.append(seg.text.strip())
                # avg_logprob is per-segment log probability; convert to rough confidence
                seg_confs.append(min(1.0, max(0.0, (seg.avg_logprob + 1.0))))

            elapsed_ms = (time.perf_counter() - t0) * 1000
            transcript = " ".join(text_parts).strip()
            confidence = round(sum(seg_confs) / len(seg_confs), 4) if seg_confs else None

            return ASRResult(
                model_name=self.name,
                file_id=file_id,
                file_path=file_path,
                transcript=transcript,
                confidence=confidence,
                latency_ms=round(elapsed_ms, 1),
                detected_language=info.language,
                raw_response={"language": info.language, "language_probability": info.language_probability},
            )

        except Exception as e:
            return ASRResult(
                model_name=self.name,
                file_id=file_id,
                file_path=file_path,
                transcript="",
                error=str(e),
            )
