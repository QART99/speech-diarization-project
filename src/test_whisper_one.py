from pathlib import Path
from src.asr_whisper import WhisperASR

wav = Path("data/segments_merged/SPEAKER_00_0.wav")

asr = WhisperASR(model_size="small", language="ru")

print("Файл:", wav)
text = asr.transcribe(wav)
print("Результат:")
print(text)
