from pathlib import Path
from faster_whisper import WhisperModel


class WhisperASR:
    def __init__(self, model_size: str = "small", language: str = "ru"):
        self.language = language
        self.model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8"  # оптимально для CPU
        )

    def transcribe(self, wav_path: Path) -> str:
        segments, info = self.model.transcribe(
            wav_path.as_posix(),
            language=self.language,
            beam_size=5
        )

        text_parts = []
        for segment in segments:
            text_parts.append(segment.text.strip())

        return " ".join(text_parts)
