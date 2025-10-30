from pydub import AudioSegment
from pydub.silence import detect_silence

def extract_speech_segment_from_audio(audio_file, start_time, stop_time, output_path="files/output_pydub_extracted_segment/speech_segment.wav"):
    audio = AudioSegment.from_file(audio_file)

    # Convert seconds to milliseconds
    start_ms = start_time * 1000
    end_ms = stop_time * 1000
    segment = audio[start_ms:end_ms]

    segment.export(output_path, format="wav")

def get_extracted_speech_segment_path():
    return "files/output_pydub_extracted_segment/speech_segment.wav"


def trim_trailing_silence(audio: AudioSegment, silence_thresh=-30, chunk_size=10):
    """
    Trims trailing silence from an AudioSegment.
    :param audio: AudioSegment
    :param silence_thresh: Silence threshold in dBFS (default: -40dB)
    :param chunk_size: Resolution in ms (default: 10ms)
    :return: Trimmed AudioSegment
    """
    silence_ranges = detect_silence(audio, min_silence_len=chunk_size, silence_thresh=silence_thresh)

    if not silence_ranges:
        return audio

    # Find the last non-silent point
    last_silence_start = None
    for start, end in silence_ranges:
        if end == len(audio):  # only consider silence at the end
            last_silence_start = start
            break

    if last_silence_start is not None:
        return audio[:last_silence_start]

    return audio


# FOR DEBUG
if __name__ == "__main__":
    extract_speech_segment_from_audio(audio_file="files/output_demucs_separated-audio-sources/vocals.wav",start_time = 123.910,stop_time = 129.732)