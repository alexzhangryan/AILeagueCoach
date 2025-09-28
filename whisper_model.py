import whisper
import torch

print(torch.cuda.is_available())

model = whisper.load_model("medium").to("cuda")
result = model.transcribe("Rogue.mp3")
print(result["text"])

FILENAME = "output.txt"

with open(FILENAME, "w", encoding="utf-8") as file_object:
    file_object.write(result["text"])
