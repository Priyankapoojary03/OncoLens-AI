from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import config


DATA_DIR = Path(config.PROCESSED_DATA_DIR)
SPLIT_DIR = Path("data/splits")

# Confirmed identical image with conflicting labels
EXCLUDE = {
    "benign (433).png",
    "malignant (145).png",
}


def create_splits():
    samples = []

    for label, class_name in enumerate(config.CLASS_NAMES):
        folder = DATA_DIR / class_name.lower()

        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in config.IMAGE_EXTENSIONS and path.name not in EXCLUDE:
                samples.append([str(path), label])

    df = pd.DataFrame(samples, columns=["path", "label"])

    train, temp = train_test_split(
        df,
        test_size=config.VALIDATION_SPLIT + config.TEST_SPLIT,
        stratify=df["label"],
        random_state=config.SEED,
    )

    val, test = train_test_split(
        temp,
        test_size=config.TEST_SPLIT / (
            config.VALIDATION_SPLIT + config.TEST_SPLIT
        ),
        stratify=temp["label"],
        random_state=config.SEED,
    )

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(SPLIT_DIR / "train.csv", index=False)
    val.to_csv(SPLIT_DIR / "validation.csv", index=False)
    test.to_csv(SPLIT_DIR / "test.csv", index=False)

    print(f"Train      : {len(train)}")
    print(f"Validation : {len(val)}")
    print(f"Test       : {len(test)}")
    print(f"Total      : {len(df)}")


if __name__ == "__main__":
    create_splits()
