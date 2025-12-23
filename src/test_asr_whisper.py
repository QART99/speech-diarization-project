from pathlib import Path
from src.asr_whisper import WhisperASR

segments_dir = Path("data/segments_merged")

print("Файлы для ASR:")
for wav in segments_dir.glob("*.wav"):
    print(" -", wav.name)

input("Нажми Enter, если файлы есть...")


segments_dir = Path("data/segments_merged")
results_dir = Path("data/results")
results_dir.mkdir(parents=True, exist_ok=True)

asr = WhisperASR(model_size="small")

output_txt = results_dir / "transcripts.txt"

with open(output_txt, "w", encoding="utf-8") as f:
    for wav in sorted(segments_dir.glob("*.wav")):
        speaker = wav.stem.split("_")[0]
        text = asr.transcribe(wav)

        f.write(f"{speaker}: {text}\n")
        print(f"{wav.name} → OK")

print("\nГотово! Результат в:", output_txt)
