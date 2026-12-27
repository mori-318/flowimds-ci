"""Regression tests for bugs found while covering untested pipeline paths."""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from flowimds import Pipeline
from flowimds.utils.image_io import write_image


class SlowOnDarkStep:
    """Delay dark images so that parallel tasks finish out of order."""

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Return the image unchanged, sleeping first when it is dark."""
        if image[0, 0, 0] == 0:
            time.sleep(0.05)
        return image


@pytest.fixture
def same_name_dir(tmp_path: Path) -> Path:
    """Create ``a/x.png`` (dark) and ``b/x.png`` (bright)."""
    root = tmp_path / "in"
    for name, value in (("a", 0), ("b", 200)):
        write_image(str(root / name / "x.png"), np.full((8, 8, 3), value, np.uint8))
    return root


def test_parallel_results_keep_input_order(same_name_dir: Path, tmp_path: Path) -> None:
    """Results and flattened names must not depend on thread timing."""
    pipeline = Pipeline(steps=[SlowOnDarkStep()], worker_count=2)
    result = pipeline.run(input_path=same_name_dir, recursive=True)
    result.save(tmp_path / "out")

    sources = [p.input_path for p in result.processed_images]
    assert sources == [same_name_dir / "a/x.png", same_name_dir / "b/x.png"]
    first = cv2.imread(str(tmp_path / "out/x.png"))
    assert first is not None
    assert first[0, 0, 0] == 0


def test_saving_twice_does_not_double_the_count(
    same_name_dir: Path, tmp_path: Path
) -> None:
    """A second ``save`` reports only its own outputs."""
    result = Pipeline(steps=[]).run(input_path=same_name_dir, recursive=True)
    result.save(tmp_path / "first")
    result.save(tmp_path / "second")

    assert result.processed_count == 2
    assert {m.output_path.parent for m in result.output_mappings} == {
        tmp_path / "second"
    }


def test_rerun_does_not_keep_previous_input_path(same_name_dir: Path) -> None:
    """Settings of a run on arrays must not mention an earlier directory."""
    pipeline = Pipeline(steps=[])
    pipeline.run(input_path=same_name_dir)
    result = pipeline.run(input_arrays=[np.zeros((4, 4, 3), np.uint8)])

    assert result.settings["input_path"] is None


def test_single_path_can_be_saved_with_structure(
    same_name_dir: Path, tmp_path: Path
) -> None:
    """One explicit file must be saved when ``preserve_structure`` is set."""
    result = Pipeline(steps=[]).run(input_paths=[same_name_dir.resolve() / "a/x.png"])
    result.save(tmp_path / "out", preserve_structure=True)

    assert result.failed_count == 0
    assert (tmp_path / "out/x.png").exists()
