"""Print where the external datasets belong (no Kaggle credentials required).

The numerical and text datasets are included in ``data/``. The flower images are
not: download ``archive.zip`` from the Kaggle URL below and extract it into
``data/images/raw/flowers/`` so the directory contains one folder per class
(daisy, dandelion, rose, sunflower, tulip).
"""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

DATASETS = {
    "Flowers Recognition (external)": {
        "url": "https://www.kaggle.com/datasets/alxmamaev/flowers-recognition",
        "target": PROJECT / "data" / "images" / "raw" / "flowers",
    },
    "CarDekho vehicle prices (included)": {
        "url": "https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho",
        "target": PROJECT / "data" / "numerical" / "raw" / "cardekho" / "Car details v3.csv",
    },
    "UCI SMS Spam Collection (included)": {
        "url": "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
        "target": PROJECT / "data" / "text" / "raw" / "sms_spam" / "SMSSpamCollection",
    },
}


def main():
    for name, info in DATASETS.items():
        print(f"{name}")
        print(f"  source : {info['url']}")
        print(f"  target : {info['target'].relative_to(PROJECT)}")
        print(f"  present: {info['target'].exists()}\n")


if __name__ == "__main__":
    main()
