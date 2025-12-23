from pathlib import Path
import json
import wave

from vosk import Model, KaldiRecognizer


class VoskASR:
    def __init__(self, model_path: Path, sample_rate: int = 16000):
        if not model_path.exists():
            raise FileNotFoundError(f"Vosk model not found: {model_path}")

        self.model = Model(model_path.as_posix())
        self.sample_rate = sample_rate

    def transcribe_wav(self, wav_path: Path) -> str:
        """Распознаёт один wav-файл и возвращает текст"""

        with wave.open(wav_path.as_posix(), "rb") as wf:
            rec = KaldiRecognizer(self.model, wf.getframerate())
            rec.SetWords(True)

            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                rec.AcceptWaveform(data)

            result = json.loads(rec.FinalResult())
            return result.get("text", "").strip()
