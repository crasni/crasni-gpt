from pathlib import Path

import wget

DATASET_PATH = "./data/dailydialog.txt"
TINY_SHAKESPEARE_DATASET_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
# DAILY_DIALOG_URL = "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/train.zip"
dataset_file = Path(DATASET_PATH)

if not dataset_file.is_file():
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    filename = wget.download(TINY_SHAKESPEARE_DATASET_URL, out=DATASET_PATH)
    print()
    print(f"{filename} downloaded successfully.")
else:
    print(f"{DATASET_PATH} already exists.")
