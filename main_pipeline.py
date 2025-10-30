import torch
from demucs_audio_source_separation import separate_audio_sources, get_vocals_source_audio # Stage 1 functionality: Extract vocals source
from pyannote_speaker_diarization import speaker_diarization # Stage 2 functionality: Speaker diarization
from pydub_audio_manipulations import AudioSegment, extract_speech_segment_from_audio, get_extracted_speech_segment_path, trim_trailing_silence
from whisper_speech_to_text import transcribe_audio_segment # Stage 4 functionality: Speech-to-Text
from cloud_translation_api_speech_translation import translate_speech # Stage 5 functionality: Text Translation
from coqui_text_to_speech import text_to_speech # Stage 6 functionality: Text-to-Speech

device = "cuda:0" if torch.cuda.is_available() else "cpu"

input_file = "files/input_file/One Punch Man/saitama-king.WAV"
input_audio = AudioSegment.from_file(input_file) # Create AudioSegment object from the input file (for audio operations)
input_audio_duration_ms = len(input_audio) # Get input audio's length

# Create an output Audio, filled with silence and with length equal to the length of the input file
output_audio = AudioSegment.silent(duration=input_audio_duration_ms)

# Stage 1: Apply Audio Source Separation to get only the vocals/speech (without background noise or music)
separate_audio_sources(input_file, device=device)
vocals_source_audio = get_vocals_source_audio()

# Stage 2: Apply Speaker Diarization to identify when there is a speech (timestamps) and who spoke
diarization = speaker_diarization(vocals_source_audio, device=device)

# Additionally, map the speaker with a voice audio file, which is needed later for the Text-to-Speech stage
speakers = {
    "SPEAKER_00": "files/voices/king_2.wav",
    "SPEAKER_01": "files/voices/saitama.wav",
}

# Create a list structure of the diarization to be able to access the next turn with index (needed for the construction of the output audio)
diarization_list = list(diarization.itertracks(yield_label=True))

# Iterate trough each segment/turn/diarization
for current_turn_index , (turn, _, speaker) in enumerate(diarization.itertracks(yield_label=True)):
    # Stage 3: Extract the current speech segment from the full voice file (using the start and end speech timestamps)
    extract_speech_segment_from_audio(vocals_source_audio, start_time=turn.start, stop_time=turn.end)
    # Stage 4: Apply Transcription on the current speech segment (Speech-to-Text)
    transcription = transcribe_audio_segment(audio_segment=get_extracted_speech_segment_path(), speaker=speaker, language="japanese")
    # Stage 5: Translate the Transcription (with Google Translation API)
    translation = translate_speech(speech_text=transcription['text'], speaker=speaker, target_language="en")
    # print(f"{speaker}: {transcription} -> {translation}")

    # Get the next turn's start (timestamp in ms)
    next_turn_start_ms = None
    if current_turn_index < len(diarization_list) - 1: # Prevent index out of bounds
        next_turn, _, _ = diarization_list[current_turn_index + 1] # Get the next turn, using the current turn's index + 1
        next_turn_start_ms = (next_turn.start * 1000) # Convert the next_turn's start to ms

    current_turn_start_ms = turn.start * 1000 # Get the current turn's start (timestamp to ms)
    current_turn_end_ms = turn.end * 1000

    # Stage 6: Generate/Synthesize a speech (segment) with the Translation as the text to be spoken (Text-to-Speech)
    generated_segment_speech = text_to_speech(text=translation, language="en", speaker_voice=speakers.get(speaker))
    generated_segment_speech = generated_segment_speech.set_frame_rate(input_audio.frame_rate)
    generated_segment_speech = generated_segment_speech.set_channels(input_audio.channels)
    trimmed_generated_segment_speech = trim_trailing_silence(generated_segment_speech) # Trim/Remove the silence at the end of the generated speech segment

    speed_factor = 1 # Default speed factor (1 => do not change the speed of the speech)
    turn_gap_ms = 100 # Gap between speech segments
    current_turn_max_duration_ms = None

    # Adjust the speech segments
    if next_turn_start_ms is not None: # If the next turn's start exists (there is a next segment)
        current_to_next_segment_gap_ms = next_turn_start_ms - current_turn_end_ms
        if current_to_next_segment_gap_ms > turn_gap_ms:
            current_turn_max_duration_ms = next_turn_start_ms - current_turn_start_ms - turn_gap_ms # Calculate the max allowed duration for the current segment
        else:
            current_turn_max_duration_ms = next_turn_start_ms - current_turn_start_ms
        # If the generated speech segment is longer than the allowed duration. Additionally,
        # Ensure the current turn's max allowed duration is positive value to avoid division by 0 or a negative speed factor
        if len(trimmed_generated_segment_speech) > current_turn_max_duration_ms: #  and (current_turn_max_duration_ms > 0)
            speed_factor = len(trimmed_generated_segment_speech) / current_turn_max_duration_ms # Calculate speed factor
            generated_segment_speech = trimmed_generated_segment_speech.speedup(playback_speed=speed_factor, crossfade=0) # Speedup the current segment to fit in the max allowed duration

    # Stage 7: Overlay the generated speech segment onto the silent base - This is the Reconstruction part:
    # Will combine the speech segments back together at the correct moment/timestamp and in the correct order
    output_audio = output_audio.overlay(generated_segment_speech, position=current_turn_start_ms)

# Save the result
output_audio = output_audio.normalize(headroom=1.0) # Normalize the segment before overlaying. This scales the audio to a safe peak level
output_audio.export("files/output_final-dub-audio/vocal_output.wav", format="wav") # WAV is PCM – no bitrate needed