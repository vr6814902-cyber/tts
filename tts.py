import torch
from TTS.api import TTS

# Check if GPU is available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Initialize the latest XTTS v2 model
tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

# Generate speech to a file
# For XTTS, you can provide a 6-second speaker_wav to clone a voice
input_text = ""

with open('input.txt', 'r') as file:
    input_text = file.read()

tts.tts_to_file(
    text=input_text,
    speaker_wav=r"C:\code\miniproject\audio_file\audio.wav", 
    language="en",
    file_path="output.wav"
)   