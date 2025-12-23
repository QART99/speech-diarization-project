from pathlib import Path
from src.audio_prep import load_audio, slice_audio, save_wav
from src.diarization import diarize
from src.segment_merge import merge_segments
from src.segment_utils import filter_short_segments

wav_path = Path("data/audio/temp_audio.wav")

audio = load_audio(wav_path)

segments = diarize(audio, wav_path, method="pyannote")

segments = filter_short_segments(segments, min_duration=2.0)
segments = merge_segments(segments)

output_dir = Path("data/segments_merged")
output_dir.mkdir(parents=True, exist_ok=True)

for i, seg in enumerate(segments):
    chunk = slice_audio(audio, seg["start"], seg["end"])
    out_path = output_dir / f"{seg['speaker']}_{i}.wav"
    save_wav(out_path, chunk)

print(f"Всего сегментов: {len(segments)}")

for seg in segments:
    print(
        f"{seg['speaker']} | "
        f"{seg['end'] - seg['start']:.2f} сек"
    )
