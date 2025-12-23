# Библиотеки
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import soundfile as sf
import librosa

@dataclass
class AudioData:
    y: np.ndarray # Массив аудио
    sr: int # Частота дисретизации

def load_audio(path: Path, target_sr: int = 16000, mono: bool = True) -> AudioData:
    """
    Загружает WAV/аудио и приводит к target_sr и mono.
    Возвращает float32 массив в диапазоне [-1, 1].
    """
    y, sr = librosa.load(path.as_posix(), sr=target_sr, mono=mono)
    y = y.astype(np.float32)
    return AudioData(y=y, sr=target_sr)

def save_wav(path: Path, audio: AudioData) -> None:
    """
    Сохраняет wav (PCM float)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path.as_posix(), audio.y, audio.sr)
    
def slice_audio(audio: AudioData, start_sec: float, end_sec: float) -> AudioData:
    """
    Вырезает срез из аудио от start до end (в секундах).
    """
    start = int(max(0.0, start_sec) * audio.sr)
    end = int(min(end_sec, len(audio.y) / audio.sr) * audio.sr)
    chunk = audio.y[start:end]
    return AudioData(y=chunk, sr=audio.sr)

def slice_by_diarization(
    audio: AudioData,
    segments: List[Dict],
    output_dir: Path
) -> List[Path]:
    """
    Нарезает аудио по результатам диаризации
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for i, seg in enumerate(segments):
        chunk = slice_audio(audio, seg["start"], seg["end"])

        out_path = output_dir / f"seg_{i:03d}_{seg['speaker']}.wav"
        save_wav(out_path, chunk)

        saved.append(out_path)

    return saved

