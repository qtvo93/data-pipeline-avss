from pydub import AudioSegment
import csv


if __name__ == "__main__":
    audio = AudioSegment.from_mp3("track33.mp3")
    import logging
    from utils import setup_logging, get_logger

    setup_logging()
    logger = get_logger(__name__)
    logger.info("frame_rate=%s", audio.frame_rate)
