import torchaudio
from demucs.apply import apply_model
from demucs.pretrained import get_model
from demucs.audio import AudioFile
from pathlib import Path


def separate_audio_sources(input_file, device="cpu"):
    model = get_model(name="htdemucs").to(device)  # Load Demucs model; Move it to GPU (if available)

    # Set up the audio as appropriate wav for the model (mono with sample rate equal to the sample rate with which the model works)
    wav = AudioFile(Path(input_file)).read(streams=0, samplerate=model.samplerate)

    # Extract the sources (bass, drums, vocals, others) from the given audio (formated - wav) using the Demucs model
    sources = apply_model(model,
                          wav[None],  # Mix (shape: [1, channels, samples])
                          split=True,  # Chunk the input into overlapping windows
                          overlap=0.25  # Overlap of the chunks
                          )[0]

    # Save each audio source - will need the vocals.wav file for the next stage of the pipeline
    for source, name in zip(sources, model.sources):
        print(f"Saving {name} source from {input_file} audio")
        torchaudio.save(f"files/output_demucs_separated-audio-sources/{name}.wav", source.cpu(), model.samplerate)


def get_vocals_source_audio():
    return "files/output_demucs_separated-audio-sources/vocals.wav"


if __name__ == "__main__":
    separate_audio_sources("files/input_file/one_punch_full.WAV", device="cuda")