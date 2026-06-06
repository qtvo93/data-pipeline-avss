from pydub import AudioSegment
import logging
from utils import setup_logging, get_logger


if __name__ == "__main__":
    setup_logging()
    logger = get_logger(__name__)

    track_name = "data/track33.mp3"
    second = 0.5
    logger.info(track_name)

    # Load the mp3 file
    audio = AudioSegment.from_mp3(track_name)

    # Inspect basic info
    logger.info(f"Duration: {len(audio) / 1000:.2f} seconds")
    logger.info(f"Channels: {audio.channels}")
    logger.info(f"Frame rate (sample rate): {audio.frame_rate} Hz")
    logger.info(f"Sample width: {audio.sample_width} bytes")

    # Cut out the first 10 seconds (10000 milliseconds)
    trimmed_audio = audio[second * 1000 :]
    # trimmed_audio = audio[:15*1000] + audio[20*1000:]

    # Export the result (can be mp3 or wav)
    trimmed_audio.export(track_name, format="mp3")
