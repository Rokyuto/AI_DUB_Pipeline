import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

# Model name
model_id = "openai/whisper-large-v3-turbo"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Specifies the data type used for model weights:
# float16 for fast inference (when on GPU)
# float32 for more precision but with higher memory usage (when on CPU)
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# Load model
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id,
    torch_dtype=torch_dtype, # data type used for model weights (float16)
    low_cpu_mem_usage=True,  # less RAM used during loading
    use_safetensors=True     # safe and fast loading format
).to(device)                 # move the model to GPU

# Load processor for feature extraction + decoding
processor = AutoProcessor.from_pretrained(model_id)

# Pipeline allows transcribing audios with arbitrary length
pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    chunk_length_s=30, # Split the audio to shorter ones (30 seconds is optimal for the Chunked algorithm)
    batch_size=32,
    torch_dtype=torch_dtype,
    device=device,
)


def transcribe_audio_segment(audio_segment, speaker, language="en"):
    generate_kwargs = {
        "task": "transcribe",  # Default task of the model
        "language": language, # Sample's language; Default language is English
        "return_timestamps": True  # For longer than 30-seconds audios
    }
    transcription = pipe(audio_segment, generate_kwargs=generate_kwargs)
    with open("files/output_whisper_speech-to-text/transcription.txt", "w+", encoding="utf-8") as transcription_file:
        transcription_file.write(f"{speaker} : {transcription['text']}")
    return transcription


# FOR DEBUG
if __name__ == "__main__":
    transcription = transcribe_audio_segment("files/output_pydub_extracted_segment/extracted_segment/speech_segment.wav","speaker_0", language="turkish")
    print(transcription)