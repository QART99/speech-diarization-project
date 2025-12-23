from pathlib import Path
import json

from src.asr_vosk import VoskASR

# Пути
SEGMENTS_DIR = Path("data/segments_merged")
MODEL_PATH = Path("data/models/vosk-model-ru")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Проверка сегментов
wav_files = sorted(SEGMENTS_DIR.glob("*.wav"))

if not wav_files:
    raise RuntimeError("❌ Нет wav-файлов в data/segments_merged")

print("Файлы для ASR:")
for f in wav_files:
    print(" -", f.name)

input("Нажми Enter, если файлы есть...")

# Инициализация ASR
asr = VoskASR(model_path=MODEL_PATH)

results = []

for wav_path in wav_files:
    print(f"ASR: {wav_path.name}")
    text = asr.transcribe_wav(wav_path)

    results.append({
        "file": wav_path.name,
        "speaker": wav_path.stem.split("_")[0],
        "text": text
    })

# Сохранение результата
out_path = RESULTS_DIR / "transcripts_vosk.json"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n✅ Готово! Распознано файлов: {len(results)}")
print(f"📄 Результат сохранён в {out_path}")
