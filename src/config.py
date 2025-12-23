# Библиотеки
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    # Папки
    audio_dir: Path = Path("data/audio")
    out_dir: Path = Path("outputs")

    # Общие параметры аудио
    target_sr: int = 16000  # стандарт для большинства моделей
    mono: bool = True
    
    # Диаризация
    diar_mode: str = "pyannote"  # "pyannote" или "baseline"

    # Whisper (faster-whisper)
    whisper_model: str = "small"  # base/small/medium/large-v3
    whisper_device: str = "cpu"   # "cpu" или "cuda"
    whisper_compute_type: str = "int8"  # cpu: int8, gpu: float16

    # Vosk
    vosk_model_path: Path = Path("data/vosk_model")  # папка распакованной модели

    # Служебное
    min_segment_sec: float = 0.8 # слишком короткие сегменты часто ухудшают качество ASR

    def ensure_dirs(self) -> None:
        """
        ensure_dirs() создаёт нужные папки вывода (чтобы не падало при сохранении результатов).
        """
        (self.out_dir / "diarization").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "transcripts").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "sentiment").mkdir(parents=True, exist_ok=True)
        (self.out_dir / "reports").mkdir(parents=True, exist_ok=True)