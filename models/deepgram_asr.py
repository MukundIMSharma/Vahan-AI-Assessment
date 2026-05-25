"""Deepgram Nova-2 ASR wrapper — vanilla and keyword-boosted variants (SDK v7)."""
import time
from deepgram import DeepgramClient
from deepgram.types.listen_v1response import ListenV1Response
from models.base import BaseASR, ASRResult

BANGALORE_LOCALITIES = [
    "Koramangala", "Indiranagar", "Whitefield", "Electronic City", "Marathahalli",
    "Jayanagar", "Rajajinagar", "Hebbal", "Yelahanka", "Banashankari",
    "HSR Layout", "BTM Layout", "Majestic", "Silk Board", "Bellandur",
    "Sarjapur", "Bommanahalli", "KR Puram", "Peenya", "Yeshwanthpur",
    "Byatarayanapura", "Kadugondanahalli", "Hesaraghatta", "Chikkabanavara",
    "Rajarajeshwarinagar", "Kothanur Dinne", "Thanisandra", "Doddanekundi",
    "Kengeri Upanagara", "Thalaghattapura",
]


class DeepgramASR(BaseASR):
    """
    Wraps Deepgram Nova-2 (SDK v7).
    keyword_boost=True injects all locality names via the `keywords` parameter,
    a production-relevant feature for entity-heavy use cases.
    """
    def __init__(self, api_key: str, keyword_boost: bool = False, language: str = "hi"):
        self.client = DeepgramClient(api_key=api_key)
        self.keyword_boost = keyword_boost
        self.language = language
        self.name = "deepgram_nova2_boosted" if keyword_boost else "deepgram_nova2"

    def transcribe(self, file_path: str, file_id: str = "") -> ASRResult:
        try:
            with open(file_path, "rb") as f:
                audio_bytes = f.read()

            kwargs = dict(
                request=audio_bytes,
                model="nova-2",
                language=self.language,
                smart_format=True,
                punctuate=True,
            )
            if self.keyword_boost:
                # Deepgram keywords format: "word:intensity"
                kwargs["keywords"] = [f"{loc}:3" for loc in BANGALORE_LOCALITIES]

            t0 = time.perf_counter()
            response = self.client.listen.v1.media.transcribe_file(**kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            if not isinstance(response, ListenV1Response):
                return ASRResult(
                    model_name=self.name, file_id=file_id, file_path=file_path,
                    transcript="", error="Unexpected response type (async callback?)"
                )

            alt = response.results.channels[0].alternatives[0]
            transcript = alt.transcript or ""
            confidence = alt.confidence

            return ASRResult(
                model_name=self.name,
                file_id=file_id,
                file_path=file_path,
                transcript=transcript,
                confidence=round(float(confidence), 4) if confidence is not None else None,
                latency_ms=round(elapsed_ms, 1),
                detected_language=self.language,
                raw_response={"transcript": transcript, "confidence": confidence},
            )

        except Exception as e:
            return ASRResult(
                model_name=self.name,
                file_id=file_id,
                file_path=file_path,
                transcript="",
                error=str(e),
            )
