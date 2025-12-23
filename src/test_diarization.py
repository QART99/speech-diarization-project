from pathlib import Path
from src.config import Config
from src.audio_prep import load_audio
from src.diarization import diarize

cfg = Config()
cfg.ensure_dirs()

wav_path = next(cfg.audio_dir.glob("*.wav"))
audio = load_audio(wav_path, cfg.target_sr, cfg.mono)

segments = diarize(
    audio=audio,
    wav_path=wav_path,
    method=cfg.diar_mode,  # "baseline" или "pyannote"
    min_segment_sec=cfg.min_segment_sec,
)

for seg in segments:
    print(seg)