import torch
from pyannote.audio import Pipeline
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict

import numpy as np
from src.audio_prep import AudioData, slice_audio

@dataclass
class Segment:
    start: float
    end: float
    speaker: str


# BASELINE диаризация  один спикер, либо заглушка

def diarize_baseline(audio_data: AudioData) -> List[Segment]:
    """Простейшая диаризация: один спикер на весь аудиофайл."""
    duration = len(audio_data.y) / audio_data.sr
    return [Segment(start=0.0, end=duration, speaker="Speaker_0")]

# Pyanno диаризация

def diariza_pyannote(wav_path: Path, min_segment_sec: float= 0.8) -> List[Segment]:
    """
    Диаризация с помощью pyannote.audio (CPU).
    Модель скачивается автоматически при первом запуске.
    """
    from pyannote.audio import Pipeline

    # Предобученный пайплайн диаризации
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization", # сама определяет спикеров
    )

    diarization = pipeline(wav_path.as_posix())

    segments: List[Segment] = []

    for turn, _, speaker in diarization.itertracks(yield_label=True):
        start = float(turn.start)
        end = float(turn.end)

        # отбрасываем слишком короткие сегменты
        if end - start < min_segment_sec:
            continue

        segments.append(Segment(start=start, end=end, speaker=speaker))

    return segments

# Единая точка входа

def diarize(audio: AudioData, wav_path: Path, method: str="baseline", min_segment_sec: float=0.8) -> List[Dict]:
    """Унифицированная функция диаризации.
    Возвращает список словарей [{start,end,speaker}]"""
    if method == "baseline":
        return diarize_baseline(audio)
    elif method == "pyannote":
        segments = diariza_pyannote(
            wav_path=wav_path,
            min_segment_sec=min_segment_sec)
    else:
        raise ValueError(f"Unknown diarization method: {method}")
    # приводим к стандартному формату
    return [
        {
            "start": round(s.start, 2),
            "end": round(s.end, 2),
            "speaker": s.speaker
        }
        for s in segments
    ]