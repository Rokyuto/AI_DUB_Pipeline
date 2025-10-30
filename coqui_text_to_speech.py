import torch
from TTS.api import TTS
from pydub import AudioSegment

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load YourTTS model (pretrained multilingual model with voice cloning support)
# tts = TTS(model_name="tts_models/multilingual/multi-dataset/your_tts", progress_bar=False).to(device)
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False).to(device)

def text_to_speech(text, language, speaker_voice):
    output_path = "files/output_coqui-ai_text-to-speech/output.wav"

    # Generate speech
    tts.tts_to_file(text, # Text to be synthesized
                    speaker_wav=speaker_voice, # Voice that will be cloned
                    language=language, # Language of the output file.
                    file_path=output_path, # Output file
                    split_sentences=False,
                    speed=2.2 # 1.85 ; 2.05
                    )

    # Return the result as a Pydub AudioSegment (will be used for construction the final output from the segments, which are these generated speech files)
    return AudioSegment.from_file(output_path)

if __name__ == "__main__":
    text_to_speech("Maybe", "en", "files/voices/mesut_bg_voice.wav")