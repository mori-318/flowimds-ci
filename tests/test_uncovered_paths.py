"""Tests for behaviour that the coverage report showed as never executed."""

from pathlib import Path

import numpy as np
import pytest

from flowimds import BinarizeStep, Pipeline, RotateStep
from flowimds.steps.base import to_grayscale, validate_odd_integer
from flowimds.utils.image_discovery import collect_image_paths


@pytest.mark.parametrize("workers", [1, 2])
def test_logging_run_reports_progress(
    simple_input_dir: Path,
    output_dir: Path,
    capsys: pytest.CaptureFixture[str],
    workers: int,
) -> None:
    """Logging must not change the results of sequential or parallel runs."""
    pipeline = Pipeline(steps=[], worker_count=workers, log=True)
    result = pipeline.run(input_path=simple_input_dir)
    result.save(output_dir)

    expected = len(collect_image_paths(simple_input_dir))
    assert result.processed_count == expected
    assert len(list(output_dir.iterdir())) == expected
    out = capsys.readouterr().out
    assert f"Starting pipeline with {expected} images | workers: {workers}" in out
    assert f"Saving {expected} images" in out


@pytest.mark.parametrize("workers", [1, 2])
def test_unreadable_files_are_reported(tmp_path: Path, workers: int) -> None:
    """Broken image files count as failures instead of raising."""
    broken = [tmp_path / "a.png", tmp_path / "b.png"]
    for path in broken:
        path.write_bytes(b"not an image")
    result = Pipeline(steps=[], worker_count=workers).run(input_path=tmp_path)

    assert result.processed_count == 0
    assert result.failed_files == [str(path) for path in broken]


@pytest.mark.parametrize("workers", [1, 2])
def test_arrays_are_saved_with_generated_names(output_dir: Path, workers: int) -> None:
    """In-memory images get sequential names, and invalid items are reported."""
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    pipeline = Pipeline(steps=[], worker_count=workers)
    result = pipeline.run(input_arrays=[image, image, "x"])  # type: ignore[list-item]
    result.save(output_dir)

    names = sorted(path.name for path in output_dir.iterdir())
    assert names == ["image_1.png", "image_2.png"]
    assert result.failed_files == ["array_3"]


@pytest.mark.parametrize("workers", [1, 2])
def test_failed_writes_are_reported(output_dir: Path, workers: int) -> None:
    """Images that cannot be encoded are listed as failures after saving."""
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    pipeline = Pipeline(steps=[], worker_count=workers)
    result = pipeline.run(input_arrays=[empty, empty])
    result.save(output_dir)

    assert result.processed_count == 0
    assert sorted(result.failed_files) == ["array_1", "array_2"]


@pytest.mark.parametrize(("expand", "expected"), [(True, (71, 71)), (False, (40, 60))])
def test_rotate_by_arbitrary_angle(expand: bool, expected: tuple[int, int]) -> None:
    """A 45 degree rotation expands the canvas only when requested."""
    step = RotateStep(45, expand=expand)
    rotated = step.apply(np.zeros((40, 60, 3), dtype=np.uint8))

    assert step.angle == 45.0
    assert rotated.shape[:2] == expected


def test_invalid_arguments_are_rejected(tmp_path: Path) -> None:
    """Validation helpers reject values outside the documented range."""
    with pytest.raises(ValueError, match="either 'otsu' or 'fixed'"):
        BinarizeStep(mode="unknown")
    with pytest.raises(ValueError, match="positive integer"):
        validate_odd_integer(True, argument_name="size")
    with pytest.raises(ValueError, match="at least 3"):
        validate_odd_integer(1, argument_name="size", minimum=3)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        collect_image_paths(tmp_path / "missing")


def test_single_channel_image_becomes_two_dimensional() -> None:
    """A trailing channel axis of one is dropped."""
    assert to_grayscale(np.zeros((5, 6, 1), dtype=np.uint8)).shape == (5, 6)
