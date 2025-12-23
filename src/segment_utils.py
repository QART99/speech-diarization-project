from typing import List, Dict

def filter_short_segments(
    segments: List[Dict],
    min_duration: float = 2.0
) -> List[Dict]:
    """
    Удаляет сегменты короче min_duration секунд.
    """
    filtered = []

    for seg in segments:
        duration = seg["end"] - seg["start"]
        if duration >= min_duration:
            filtered.append(seg)

    return filtered
