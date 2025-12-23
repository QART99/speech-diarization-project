from typing import List, Dict

def merge_segments(
    segments: List[Dict],
    max_pause: float = 0.5
) -> List[Dict]:
    """
    Объединяет соседние сегменты одного спикера,
    если пауза между ними меньше max_pause (в секундах).
    """

    if not segments:
        return []

    merged = []
    current = segments[0].copy()

    for seg in segments[1:]:
        same_speaker = seg["speaker"] == current["speaker"]
        small_pause = seg["start"] - current["end"] <= max_pause

        if same_speaker and small_pause:
            # расширяем текущий сегмент
            current["end"] = seg["end"]
        else:
            merged.append(current)
            current = seg.copy()

    merged.append(current)
    return merged
