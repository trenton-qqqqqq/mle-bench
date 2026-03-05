"""Tests for mlebench/utils.py — focuses on copy utilities and spot checking."""

import shutil
from pathlib import Path

import pytest

from mlebench.utils import parallel_copy, parallel_copytree, spot_check_copies


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def src_dir(tmp_path):
    """A source directory containing a handful of small files."""
    d = tmp_path / "src"
    d.mkdir()
    for i in range(20):
        (d / f"file_{i:03d}.txt").write_text(f"content {i}")
    return d


@pytest.fixture
def dst_dir(tmp_path):
    """An empty destination directory."""
    d = tmp_path / "dst"
    d.mkdir()
    return d


# ---------------------------------------------------------------------------
# spot_check_copies
# ---------------------------------------------------------------------------


class TestSpotCheckCopies:
    def test_passes_when_all_destinations_exist(self, tmp_path):
        files = []
        for i in range(10):
            f = tmp_path / f"file_{i}.txt"
            f.write_text("x")
            files.append((f, f))  # src == dst (already exists)
        spot_check_copies(files)  # should not raise

    def test_raises_when_destination_missing(self, tmp_path):
        src = tmp_path / "exists.txt"
        src.write_text("x")
        missing = tmp_path / "missing.txt"
        copies = [(src, missing)]
        with pytest.raises(AssertionError, match="missing.txt"):
            spot_check_copies(copies)

    def test_empty_list_does_not_raise(self):
        spot_check_copies([])

    def test_checks_approximately_ten_percent(self, tmp_path, monkeypatch):
        """Verify the sample size is ~10% of the list, not all files."""
        checked = []
        real_exists = Path.exists

        def tracking_exists(self):
            checked.append(self)
            return real_exists(self)

        monkeypatch.setattr(Path, "exists", tracking_exists)

        files = []
        for i in range(100):
            f = tmp_path / f"f{i}.txt"
            f.write_text("x")
            files.append((f, f))

        spot_check_copies(files, pct=0.1)
        assert len(checked) == 10  # 10% of 100

    def test_respects_max_n_cap(self, tmp_path):
        """max_n should cap the number of checks even if pct would be higher."""
        checked = []
        real_exists = Path.exists

        def tracking_exists(self):
            checked.append(self)
            return real_exists(self)

        files = []
        for i in range(500):
            f = tmp_path / f"f{i}.txt"
            f.write_text("x")
            files.append((f, f))

        import unittest.mock as mock

        with mock.patch.object(Path, "exists", tracking_exists):
            spot_check_copies(files, pct=0.5, max_n=20)

        assert len(checked) == 20

    def test_single_file_always_checked(self, tmp_path):
        f = tmp_path / "only.txt"
        f.write_text("x")
        spot_check_copies([(f, f)], pct=0.1)  # 10% of 1 = 0, but floor is 1

    def test_checks_are_evenly_spaced(self, tmp_path, monkeypatch):
        """The sample should be evenly spaced, not just the first N files."""
        checked_indices = []

        files = []
        for i in range(100):
            f = tmp_path / f"f{i:03d}.txt"
            f.write_text("x")
            files.append((f, f))

        real_exists = Path.exists

        def tracking_exists(self):
            # Extract index from filename
            checked_indices.append(int(self.stem[1:]))
            return real_exists(self)

        monkeypatch.setattr(Path, "exists", tracking_exists)
        spot_check_copies(files, pct=0.1)

        # Should be spread across range [0, 99], not clustered at the start
        assert min(checked_indices) == 0
        assert max(checked_indices) >= 90  # last sample near the end


# ---------------------------------------------------------------------------
# parallel_copy
# ---------------------------------------------------------------------------


class TestParallelCopy:
    def test_copies_files_to_destinations(self, src_dir, dst_dir):
        copies = [(src_dir / f"file_{i:03d}.txt", dst_dir / f"file_{i:03d}.txt") for i in range(5)]
        parallel_copy(copies, desc="test copy")
        for _, dst in copies:
            assert dst.exists()
            assert dst.read_text() == (src_dir / dst.name).read_text()

    def test_creates_nested_destination_directories(self, src_dir, tmp_path):
        dst = tmp_path / "deep" / "nested" / "dir" / "file.txt"
        copies = [(src_dir / "file_000.txt", dst)]
        parallel_copy(copies, desc="test nested")
        assert dst.exists()

    def test_copies_all_files(self, src_dir, dst_dir):
        copies = [(src_dir / f"file_{i:03d}.txt", dst_dir / f"file_{i:03d}.txt") for i in range(20)]
        parallel_copy(copies, desc="test all")
        assert len(list(dst_dir.glob("*.txt"))) == 20

    def test_raises_on_missing_source(self, tmp_path):
        copies = [(tmp_path / "nonexistent.txt", tmp_path / "dst.txt")]
        with pytest.raises(Exception):
            parallel_copy(copies, desc="test missing src")

    def test_spot_check_runs_automatically(self, src_dir, tmp_path, monkeypatch):
        """parallel_copy should call spot_check_copies after copying."""
        spot_check_called = []
        real_spot_check = spot_check_copies

        def tracking_spot_check(copies, **kwargs):
            spot_check_called.append(len(copies))
            return real_spot_check(copies, **kwargs)

        monkeypatch.setattr("mlebench.utils.spot_check_copies", tracking_spot_check)

        dst = tmp_path / "out"
        dst.mkdir()
        copies = [(src_dir / f"file_{i:03d}.txt", dst / f"file_{i:03d}.txt") for i in range(5)]
        parallel_copy(copies, desc="test spot check hook")

        assert len(spot_check_called) == 1
        assert spot_check_called[0] == 5

    def test_empty_copies_list(self, tmp_path):
        parallel_copy([], desc="empty")  # should not raise

    def test_large_copy_respects_max_workers(self, src_dir, tmp_path):
        """Smoke test: copying with max_workers=1 still works correctly."""
        dst = tmp_path / "out"
        dst.mkdir()
        copies = [(src_dir / f"file_{i:03d}.txt", dst / f"file_{i:03d}.txt") for i in range(10)]
        parallel_copy(copies, desc="single worker", max_workers=1)
        assert len(list(dst.glob("*.txt"))) == 10


# ---------------------------------------------------------------------------
# parallel_copytree
# ---------------------------------------------------------------------------


class TestParallelCopytree:
    def test_copies_directory_trees(self, tmp_path):
        # Create two source dirs with files
        src1 = tmp_path / "src1"
        src1.mkdir()
        (src1 / "a.txt").write_text("a")
        (src1 / "sub").mkdir()
        (src1 / "sub" / "b.txt").write_text("b")

        src2 = tmp_path / "src2"
        src2.mkdir()
        (src2 / "c.txt").write_text("c")

        dst1 = tmp_path / "dst1"
        dst2 = tmp_path / "dst2"

        parallel_copytree([(src1, dst1), (src2, dst2)], desc="test copytree")

        assert (dst1 / "a.txt").exists()
        assert (dst1 / "sub" / "b.txt").exists()
        assert (dst2 / "c.txt").exists()

    def test_spot_check_runs_automatically(self, tmp_path, monkeypatch):
        spot_check_called = []
        real_spot_check = spot_check_copies

        def tracking_spot_check(copies, **kwargs):
            spot_check_called.append(len(copies))
            return real_spot_check(copies, **kwargs)

        monkeypatch.setattr("mlebench.utils.spot_check_copies", tracking_spot_check)

        src = tmp_path / "s"
        src.mkdir()
        (src / "f.txt").write_text("x")
        dst = tmp_path / "d"

        parallel_copytree([(src, dst)], desc="test hook")
        assert len(spot_check_called) == 1

    def test_empty_copies_list(self):
        parallel_copytree([])  # should not raise
