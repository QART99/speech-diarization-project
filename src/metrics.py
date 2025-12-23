import evaluate

wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

ref = "Хвостовая часть, которую модель не видела. И всё вот."
hyp_whisper = "Часть, которую модель не видела. и все вот."
hyp_vosk = "оставная часть которую модель не видела и все вот"

# Список: [reference], [prediction]
print("WER Whisper:", wer_metric.compute(references=[ref], predictions=[hyp_whisper]))
print("WER Vosk:", wer_metric.compute(references=[ref], predictions=[hyp_vosk]))

print("CER Whisper:", cer_metric.compute(references=[ref], predictions=[hyp_whisper]))
print("CER Vosk:", cer_metric.compute(references=[ref], predictions=[hyp_vosk]))
