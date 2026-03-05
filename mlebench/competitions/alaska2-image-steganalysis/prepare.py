import random
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from mlebench.utils import parallel_copy


def prepare(raw: Path, public: Path, private: Path):
    """
    Splits the data in raw into public and private datasets with appropriate test/train splits.
    """
    # List of all train image IDs
    cover_images_dir = raw / "Cover"
    cover_images = sorted(list(cover_images_dir.glob("*.jpg")))

    # Create train, test from train split
    test_size = 5000
    new_train, new_test = train_test_split(cover_images, test_size=test_size, random_state=42)

    # Prepare dirs
    steganography_algs = ["JMiPOD", "JUNIWARD", "UERD"]
    for subdir in ["Cover", "Test"] + steganography_algs:
        (public / subdir).mkdir(parents=True, exist_ok=True)

    # Copy over new train set, giving them new ids
    parallel_copy(
        [pair for idx, fp in enumerate(new_train) for pair in [
            (fp, public / "Cover" / f"{idx + 1:05d}.jpg"),
            *((raw / alg / fp.name, public / alg / f"{idx + 1:05d}.jpg") for alg in steganography_algs),
        ]],
        desc="Copying train images",
    )

    # Populate test set — pre-compute random choices sequentially to preserve RNG state,
    # then copy in parallel
    answers_rows = []
    test_copies = []
    random.seed(0)
    random.shuffle(new_test)
    for idx, fp in enumerate(new_test):
        image_id = idx + 1  # 1-indexed
        test_id = f"{image_id:04d}.jpg"
        dest = public / "Test" / test_id

        # For the test set, we randomly select between the "Cover" (unedited image, negative class)
        # and one of the 3 steganography algorithms (positive class)
        # 1:1 ratio of positive:negative examples, and even distribution of steganography algorithms
        if random.choice([True, False]):
            # Negative class
            test_copies.append((fp, dest))
            answers_rows.append({"Id": test_id, "Label": 0})
        else:
            # Positive class
            alg = random.choice(steganography_algs)
            test_copies.append((raw / alg / fp.name, dest))
            answers_rows.append({"Id": test_id, "Label": 1})
    parallel_copy(test_copies, desc="Copying test images")

    # Write answers to file
    answers_df = pd.DataFrame(answers_rows)
    answers_df.to_csv(private / "test.csv", index=False)

    # Create sample submission
    sample_submission = answers_df.copy()
    sample_submission["Label"] = 0
    sample_submission.to_csv(public / "sample_submission.csv", index=False)

    # Checks
    assert "Id" in answers_df.columns, "Answers must have 'Id' column"
    assert "Label" in answers_df.columns, "Answers must have 'Label' column"
    assert "Id" in sample_submission.columns, "Sample submission must have 'Id' column"
    assert "Label" in sample_submission.columns, "Sample submission must have 'Label' column"
    assert (
        len(answers_df) == test_size
    ), f"Expected {test_size} test images, but got {len(answers_df)}"
    assert len(sample_submission) == len(
        answers_df
    ), f"Sample submission ({len(sample_submission)}) and answers ({len(answers_df)}) must have the same length"
    assert (
        len(test_copies) == test_size
    ), f"Expected {test_size} test images in public/Test, but got {len(test_copies)}"
