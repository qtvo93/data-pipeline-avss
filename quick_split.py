from pydub import AudioSegment

audio = "track30.mp3"

from pathlib import Path
import pandas as pd

new_audio_path = Path("track30_2.mp3")

trimmed = AudioSegment.from_mp3(audio)[1000:10000]
trimmed.export(new_audio_path, format="mp3")
