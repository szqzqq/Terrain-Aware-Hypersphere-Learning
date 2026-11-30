"""Run the Full landslide model and its frozen-Test visualizations."""
from __future__ import annotations

import argparse
import csv
import math
import os
import runpy
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "original_source"
FULL_SOURCE = SOURCE / "PROPOSED_FULL_only_VALIDATION_TES.py"
VISUALIZATION_SOURCE = SOURCE / "final_test_visualization_only.py"
SYNTHETIC = ROOT / "examples" / "synthetic"
FROZEN_FILES = (
    "best_deep_svdd.pth",
    "frozen_artifact.json",
    "VALIDATION_COMPLETE_DO_NOT_TUNE_ON_TEST.txt",
)
TEST_OUTPUTS = (
    "FINAL_TEST_metrics.csv",
    "FINAL_TEST_predictions.csv",
    "VALIDATION_AND_TEST_PROPOSED_FULL.csv",
)


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")


def check_data(root: Path, splits: tuple[str, ...]) -> None:
    for split in splits:
        for kind in ("images", "annotations"):
            directory = root / kind / split
            if not directory.is_dir():
                raise FileNotFoundError(f"Expected dataset directory: {directory}")


def demo() -> None:
    expected = SYNTHETIC / "expected_labels.csv"
    require_file(expected)
    source = runpy.run_path(str(FULL_SOURCE))
    with expected.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No expected labels in {expected}")

    for row in rows:
        name = row["sample_id"]
        image = source["read_h5_image"](SYNTHETIC / "images" / "test" / name)
        image = source["prepare_image_shape"](image)
        mask_name = name.replace("image_", "mask_", 1)
        mask = source["read_h5_mask_raw"](SYNTHETIC / "annotations" / "test" / mask_name)
        label, ratio, binary_mask = source["image_label_from_mask"](mask)
        image, _ = source["resize_image_mask_if_needed"](image, binary_mask)
        image = source["normalize_image_per_band"](image)

        expected_label = int(row["image_label"])
        expected_ratio = float(row["mask_positive_ratio"])
        if (
            image.shape != (14, 128, 128)
            or not (0 <= image.min() <= image.max() <= 1)
            or label != expected_label
            or not math.isclose(ratio, expected_ratio, rel_tol=0, abs_tol=1e-7)
        ):
            raise ValueError(f"{name}: unexpected preprocessing output")
        print(f"{name}: shape={image.shape}, coverage={ratio:.5%}, label={label}")

    print(f"PASS: preprocessing verified on {len(rows)} synthetic samples")


def run_full(stage: str, data_root: Path, run_dir: Path) -> None:
    if stage == "validation" and run_dir.exists():
        raise FileExistsError(f"Validation requires a new run directory: {run_dir}")
    if stage == "test":
        for filename in FROZEN_FILES:
            require_file(run_dir / filename)

    source = runpy.run_path(str(FULL_SOURCE))
    source["config"].data_root = str(data_root)

    if stage == "validation":
        run_dir.mkdir(parents=True, exist_ok=False)
        entry = source["run_full_validation_phase"]
        entry.__globals__["FULL_ONLY_ROOT"] = run_dir
        entry()
        return

    lock = run_dir / ".final-test.lock"
    with lock.open("x") as file:
        file.write(f"pid={os.getpid()}\n")
    try:
        for filename in TEST_OUTPUTS:
            if (run_dir / filename).exists():
                raise FileExistsError(
                    f"Test output already exists: {run_dir / filename}. "
                    "For a separate replay, use a directory containing a copy "
                    "of the frozen Validation artifacts."
                )
        entry = source["run_full_final_test_phase"]
        entry.__globals__["FULL_ONLY_ROOT"] = run_dir
        entry()
    finally:
        lock.unlink()


def visualize(data_root: Path, run_dir: Path, scratch: Path) -> None:
    for filename in FROZEN_FILES[:2]:
        require_file(run_dir / filename)
    require_file(VISUALIZATION_SOURCE)

    output = run_dir / "FINAL_TEST_VISUALIZATIONS"
    if output.exists():
        raise FileExistsError(f"Visualization output already exists: {output}")

    # The original visualizer locates its sibling model and creates a default
    # output directory on import. Keep both of those import-time effects local
    # to the temporary directory before binding the actual inputs and outputs.
    shutil.copyfile(FULL_SOURCE, scratch / FULL_SOURCE.name)
    script = scratch / VISUALIZATION_SOURCE.name
    shutil.copyfile(VISUALIZATION_SOURCE, script)
    entry = runpy.run_path(str(script))["main"]
    config = entry.__globals__["config"]
    config.data_root = str(data_root)
    config.save_dir = str(run_dir)
    entry.__globals__.update(FULL_ONLY_ROOT=run_dir, OUTPUT_DIR=output)
    output.mkdir(exist_ok=False)
    entry()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Check preprocessing on the bundled synthetic samples")
    full = commands.add_parser("full", help="Run a Full model experiment phase")
    full.add_argument("stage", choices=("validation", "test"))
    plots = commands.add_parser("visualize", help="Generate figures from the frozen Full model")
    for command in (full, plots):
        command.add_argument("--data-root", type=Path, required=True, help="Folder containing images/ and annotations/")
        command.add_argument("--run-dir", type=Path, required=True, help="Full model output and frozen artifact folder")
    args = parser.parse_args()

    if args.command != "demo":
        data_root = args.data_root.expanduser().resolve()
        run_dir = args.run_dir.expanduser().resolve()
        if run_dir == data_root or data_root in run_dir.parents:
            parser.error("--run-dir must be outside --data-root")
        is_validation = args.command == "full" and args.stage == "validation"
        splits = ("train", "validation") if is_validation else ("test",)

    try:
        require_file(FULL_SOURCE)
        if args.command != "demo":
            check_data(data_root, splits)

        # The Full source creates ./deep_svdd_fixed when loaded.
        os.environ.setdefault("MPLBACKEND", "Agg")
        with TemporaryDirectory(prefix="landslide-") as folder:
            cwd = Path.cwd()
            os.chdir(folder)
            try:
                if args.command == "demo":
                    demo()
                elif args.command == "full":
                    run_full(args.stage, data_root, run_dir)
                else:
                    visualize(data_root, run_dir, Path(folder))
            finally:
                os.chdir(cwd)
    except ModuleNotFoundError as exc:
        parser.exit(1, f"Error: {exc}. See the installation steps in README.md.\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
