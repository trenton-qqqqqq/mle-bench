import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split
from mlebench.utils import parallel_copy, read_csv


def prepare(raw: Path, public: Path, private: Path):

    # Create train, test from train split
    old_train = read_csv(raw / "train_labels.csv")
    new_train, new_test = train_test_split(old_train, test_size=0.1, random_state=0)

    # Copy over files
    new_train.to_csv(public / "train_labels.csv", index=False)
    new_test.to_csv(private / "test.csv", index=False)

    print(f"Copying {raw / 'old_leaky_data'} to {public / 'old_leaky_data'}")
    shutil.copytree(raw / "old_leaky_data", public / "old_leaky_data", dirs_exist_ok=True)

    parallel_copy(
        [(raw / "train" / file_id[0] / f"{file_id}.npy", public / "train" / file_id[0] / f"{file_id}.npy")
         for file_id in new_train["id"]],
        desc="Copying train files",
    )
    parallel_copy(
        [(raw / "train" / file_id[0] / f"{file_id}.npy", public / "test" / file_id[0] / f"{file_id}.npy")
         for file_id in new_test["id"]],
        desc="Copying test files",
    )

    # Create sample submission
    sample_submission = new_test.copy()
    sample_submission["target"] = 0.5  # Overwrite with dummy values
    sample_submission.to_csv(public / "sample_submission.csv", index=False)

    # Checks
    assert len(sample_submission) == len(
        new_test
    ), "Sample submission length does not match test length."
    assert not set(new_train["id"]).intersection(
        set(new_test["id"])
    ), "There are overlapping IDs in train and test sets."

    assert len(sample_submission) == len(
        new_test
    ), "Sample submission length does not match new test length."
