from pydub import AudioSegment
import csv
import logging
from utils import setup_logging, get_logger, CLASS_8


setup_logging()
logger = get_logger(__name__)

# with open("data/segments/chunk_labels.csv", "w", newline="") as f:
#     writer = csv.writer(f)
#     writer.writerow(["filename", "label", "class_num"])
if __name__ == "__main__":
    for t in range(33, 34, 1):
        # Load mp3
        audio = AudioSegment.from_mp3(f"data/track{t}.mp3")
        logger.info(f"Processing track{t}.mp3")

        original_label = "torpedo"
        class_dict = CLASS_8

        # Get total duration in milliseconds
        duration_ms = len(audio)
        chunk_length_ms = 1000  # 1 second

        # Create chunks
        chunks = []
        labels = []
        class_int = []

        for i in range(0, duration_ms, chunk_length_ms):
            chunk = audio[i : i + chunk_length_ms]

            # Optional: skip if chunk is less than 1 second
            if len(chunk) < chunk_length_ms:
                continue

            # Save chunk
            chunk_name = f"chunk_{i // chunk_length_ms}_track0{t}_{original_label}"
            chunk.export(f"data/segments/{chunk_name}.mp3", format="mp3")

            # Store label
            chunks.append(chunk_name)
            labels.append(original_label)
            class_int.append(class_dict[original_label])

        logger.info(f"Length: {len(chunks)}")
        logger.info(f"labels: {len(labels)}")
        logger.info(f"class_int: {len(class_int)}")

        with open("data/segments/chunk_labels.csv", "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(zip(chunks, labels, class_int))
