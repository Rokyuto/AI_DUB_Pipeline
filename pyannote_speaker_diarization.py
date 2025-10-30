from pyannote.audio import Pipeline
from pyannote.core import Annotation
import torch
import csv

# Function that uses pyannote for speakers diarization
def speaker_diarization(audio, device="cpu", diarization_save_path="files/output_pyannote-audio_diarized-speech/diarization.csv"):
    # Load pipeline
    pipeline = Pipeline.from_pretrained( "pyannote/speaker-diarization-3.1",
                                        use_auth_token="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" )

    # Move the pipeline to GPU (if available)
    pipeline.to(torch.device(device))

    # Perform diarization
    diarization = pipeline(audio)

    # Create filtered annotation
    filtered_diarization = Annotation()

    # Save the diarization in csv file a backup
    with open(diarization_save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["speaker", "start_time", "end_time"])

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            duration = turn.end - turn.start
            if duration >= 0.1: # Keep only segments longer than 100ms
                filtered_diarization[turn] = speaker # Add to filtered diarization Annotation

                start_ms = f"start={turn.start:.3f}s"
                end_ms = f"stop={turn.end:.3f}s"

                writer.writerow([speaker, start_ms, end_ms]) # Write to the CSV file

    return filtered_diarization

# FOR DEBUG
if __name__ == "__main__":
    # Output of the function with given audio
    speakers_diarization = speaker_diarization(audio="files/input_file/mesut-selin_turkish.wav")

    # Define custom speaker mapping
    speakers = {
        "SPEAKER_00": "Selin",
        "SPEAKER_01": "Mesut"
    }

    # Print diarization results (formated)
    for turn, _, speaker in speakers_diarization.itertracks(yield_label=True):
        speaker_name = speakers.get(speaker, speaker)
        print(f"{speaker_name}: start={turn.start:.3f}s stop={turn.end:.3f}s")

    # Print diarization results (in the format in which the model returns it)
    print(speakers_diarization)