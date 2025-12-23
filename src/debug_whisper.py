from faster_whisper import WhisperModel

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

segments, info = model.transcribe(
    "data/segments_merged/SPEAKER_00_0.wav",
    language="ru"
)

print("INFO:", info)

found = False
for seg in segments:
    found = True
    print(f"[{seg.start:.2f}-{seg.end:.2f}] {seg.text}")

if not found:
    print("❌ Whisper не вернул ни одного сегмента")
