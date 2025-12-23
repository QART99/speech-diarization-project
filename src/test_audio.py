# Проверка, что загружается и сохраняется аудио корректно
from pathlib import Path
from src.config import Config
from src.audio_prep import load_audio, save_wav

cfg = Config()
cfg.ensure_dirs()

wav_files = list(cfg.audio_dir.glob("*.wav"))
if not wav_files:
    raise SystemExit(f"Нет wav в папке: {cfg.audio_dir.resolve()}")

audio = load_audio(wav_files[0], target_sr=cfg.target_sr, mono=cfg.mono)
out_path = cfg.out_dir / "reports" / "prepared.wav"
save_wav(out_path, audio)

print("OK:", wav_files[0].name, "->", out_path.as_posix(), "sr =", audio.sr, "len_sec =", len(audio.y)/audio.sr)
