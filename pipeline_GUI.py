import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter.ttk import Button, Style
from tkinter import Label, Frame

from pydub.playback import play
import simpleaudio as sa
from pydub import AudioSegment

# Your pipeline imports
import torch
from demucs_audio_source_separation import separate_audio_sources, get_vocals_source_audio
from pyannote_speaker_diarization import speaker_diarization
from pydub_audio_manipulations import extract_speech_segment_from_audio, get_extracted_speech_segment_path, trim_trailing_silence
from whisper_speech_to_text import transcribe_audio_segment
from cloud_translation_api_speech_translation import translate_speech
from coqui_text_to_speech import text_to_speech


class DubGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Automated Dub Pipeline DEMO")
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.input_file = None
        self.input_playback = None
        self.output_file = "files/output_final-dub-audio/vocal_output.wav"
        self.output_playback = None

        # Predefined speaker voices
        self.speakers = {
            "SPEAKER_00": "files/voices/king_2.wav",
            "SPEAKER_01": "files/voices/saitama.wav",
        }

        self.setup_gui()

    def setup_gui(self):
        Style().configure("TButton", padding=6, relief="flat", background="#ccc")

        Button(self.root, text="Select Input Audio", command=self.select_input_audio).pack(pady=5)
        self.input_label = Label(self.root, text="No file selected")
        self.input_label.pack()

        Button(self.root, text="▶ Play Input Audio", command=self.play_input_audio).pack(pady=5)

        Frame(self.root, height=2, bd=1, relief="sunken").pack(fill="x", padx=5, pady=10)

        Label(self.root, text="Pipeline Stages (Stages 3–7 repeat for each detected speech segment):",
              font=("Arial", 10, "bold")).pack(pady=(10, 0))

        self.stages = [
            "Stage 1: Audio Source Separation",
            "Stage 2: Speaker Diarization",
            "Stage 3–7 (Per Segment):",
            "   → 3. Speech Segment Extraction",
            "   → 4. Speech-to-Text",
            "   → 5. Translation",
            "   → 6. Text-to-Speech",
            "   → 7. Vocals Audio Reconstruction",
        ]
        self.stage_labels = []
        for stage in self.stages:
            lbl = Label(self.root, text=f"{stage} - PENDING", fg="gray")
            lbl.pack(anchor="w", padx=10)
            self.stage_labels.append(lbl)

        Button(self.root, text="🚀 Run Pipeline", command=self.run_pipeline_thread).pack(pady=10)
        Button(self.root, text="▶ Play Output Audio", command=self.play_output_audio).pack(pady=5)
        Button(self.root, text="⏹ Stop Audio", command=self.stop_audio).pack(pady=5)

    def update_stage(self, index, status):
        color_map = {
            "PENDING": "gray",
            "IN PROCESS": "blue",
            "DONE": "green"
        }
        self.stage_labels[index].config(text=f"{self.stages[index]} - {status}", fg=color_map.get(status, "black"))

    def select_input_audio(self):
        default_dir = os.path.abspath("files/input_file")
        filepath = filedialog.askopenfilename(initialdir=default_dir, title="Select Input Audio",
                                              filetypes=(("WAV files", "*.wav"), ("All files", "*.*")))
        if filepath:
            self.input_file = filepath
            self.input_label.config(text=os.path.basename(filepath))

    def play_input_audio(self):
        if not self.input_file:
            messagebox.showwarning("No file", "Select an input audio file first.")
            return

        def _play():
            self.input_playback = self.play_with_simpleaudio(self.input_file)
            self.input_playback.wait_done()
            self.input_playback = None

        threading.Thread(target=_play).start()

    def play_output_audio(self):
        if not os.path.exists(self.output_file):
            messagebox.showerror("No Output", "The output audio file doesn't exist yet.")
            return

        def _play():
            self.output_playback = self.play_with_simpleaudio(self.output_file)
            self.output_playback.wait_done()
            self.output_playback = None

        threading.Thread(target=_play).start()

    def stop_audio(self):
        if self.input_playback and self.input_playback.is_playing():
            self.input_playback.stop()
            self.input_playback = None

        if self.output_playback and self.output_playback.is_playing():
            self.output_playback.stop()
            self.output_playback = None

    def play_with_simpleaudio(self, file_path):
        sound = AudioSegment.from_file(file_path)
        raw_data = sound.raw_data
        playback = sa.play_buffer(
            raw_data,
            num_channels=sound.channels,
            bytes_per_sample=sound.sample_width,
            sample_rate=sound.frame_rate
        )
        return playback

    def run_pipeline_thread(self):
        threading.Thread(target=self.run_pipeline).start()

    def run_pipeline(self):
        try:
            input_audio = AudioSegment.from_file(self.input_file)
            input_audio_duration_ms = len(input_audio)
            output_audio = AudioSegment.silent(duration=input_audio_duration_ms)

            # Stage 1
            self.update_stage(0, "IN PROCESS")
            separate_audio_sources(self.input_file, device=self.device)
            vocals_source_audio = get_vocals_source_audio()
            self.update_stage(0, "DONE")

            # Stage 2
            self.update_stage(1, "IN PROCESS")
            diarization = speaker_diarization(vocals_source_audio, device=self.device)
            self.update_stage(1, "DONE")
            diarization_list = list(diarization.itertracks(yield_label=True))

            for idx, (turn, _, speaker) in enumerate(diarization_list):
                self.update_stage(2, "IN PROCESS")

                # Stage 3
                self.update_stage(3, "IN PROCESS")
                extract_speech_segment_from_audio(vocals_source_audio, start_time=turn.start, stop_time=turn.end)
                self.update_stage(3, "DONE")

                # Stage 4
                self.update_stage(4, "IN PROCESS")
                transcription = transcribe_audio_segment(get_extracted_speech_segment_path(), speaker,
                                                         language="japanese")
                self.update_stage(4, "DONE")

                # Stage 5
                self.update_stage(5, "IN PROCESS")
                translation = translate_speech(speech_text=transcription['text'], speaker=speaker,
                                               target_language="en")
                self.update_stage(5, "DONE")

                # Stage 6
                self.update_stage(6, "IN PROCESS")
                generated_segment_speech = text_to_speech(
                    text=translation,
                    language="en",
                    speaker_voice=self.speakers.get(speaker)
                )
                generated_segment_speech = generated_segment_speech.set_frame_rate(
                    input_audio.frame_rate).set_channels(input_audio.channels)
                trimmed_generated_segment_speech = trim_trailing_silence(generated_segment_speech)
                self.update_stage(6, "DONE")

                # Stage 7
                self.update_stage(7, "PENDING")
                self.update_stage(7, "IN PROCESS")
                current_turn_start_ms = turn.start * 1000
                current_turn_end_ms = turn.end * 1000
                next_turn_start_ms = diarization_list[idx + 1][0].start * 1000 if idx < len(
                    diarization_list) - 1 else None

                current_turn_max_duration_ms = None
                turn_gap_ms = 100
                if next_turn_start_ms:
                    gap = next_turn_start_ms - current_turn_end_ms
                    current_turn_max_duration_ms = max((next_turn_start_ms - current_turn_start_ms - turn_gap_ms),
                                                       0)
                    if len(trimmed_generated_segment_speech) > current_turn_max_duration_ms > 0:
                        speed_factor = len(trimmed_generated_segment_speech) / current_turn_max_duration_ms
                        generated_segment_speech = trimmed_generated_segment_speech.speedup(
                            playback_speed=speed_factor, crossfade=0)

                output_audio = output_audio.overlay(generated_segment_speech, position=current_turn_start_ms)
                self.update_stage(7, "DONE")
                self.update_stage(2, "DONE")  # Done for 3–7 group

            output_audio = output_audio.normalize(headroom=1.0)
            output_audio.export(self.output_file, format="wav")
            messagebox.showinfo("Done", "Pipeline finished. Output audio saved.")
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")

# Run GUI
if __name__ == "__main__":
    root = tk.Tk()
    gui = DubGUI(root)
    root.mainloop()