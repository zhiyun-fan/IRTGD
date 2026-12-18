#!/usr/bin/env python3
"""Build the HyperLeaf paper inputs from the original Kaggle ZIP.

Use --check-only to verify existing inputs without the ZIP. The expected
file hashes come from the same protocol as the model fitting script.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

if __package__:
    from .protocol import DATA_SHA256
else:
    from protocol import DATA_SHA256


HERE = Path(__file__).resolve().parent
SEED = 20261013
TARGET = "GrainWeight"
CULTIVARS = ["Heerup", "Kvium", "Rembrandt", "Sheriff"]
COHORT_COLUMNS = ["ImageId", TARGET, "inferred_plot_group", "role", "cv_validation_fold"]
SHAPE = (24, 176, 102)
SOURCE_TRAIN_SHA256 = "a2aad7f27e9227a8b3048a3452289011fbedf40ef1cc5f117ea52cf2a539f6e2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_cohort(cohort: pd.DataFrame) -> dict:
    if list(cohort.columns) != COHORT_COLUMNS or len(cohort) != 480:
        raise ValueError("Expected the archived five-column, 480-image cohort.")
    if cohort.isna().any().any() or cohort.ImageId.duplicated().any():
        raise ValueError("Missing cohort metadata or duplicate ImageId.")
    if not cohort.ImageId.str.fullmatch(r"\d{5}").all():
        raise ValueError("ImageId must retain its five-digit identifier.")
    if not np.isfinite(cohort[TARGET].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite GrainWeight values.")
    if set(cohort.role) != {"train", "test"}:
        raise ValueError("Cohort roles must be train or test.")
    folds = cohort.cv_validation_fold.to_numpy()
    if not np.issubdtype(folds.dtype, np.integer):
        raise ValueError("CV fold identifiers must be integers.")
    train = cohort.role.eq("train").to_numpy()
    if np.count_nonzero(train) != 380 or not np.array_equal(folds > 0, train):
        raise ValueError("Expected 380 training images and 100 held-out images.")
    if np.bincount(folds, minlength=6).tolist() != [100, 80, 80, 80, 80, 60]:
        raise ValueError("Unexpected fixed CV fold sizes.")
    groups = cohort.groupby("inferred_plot_group", sort=True)
    if (len(groups) != 24 or not groups.size().eq(20).all()
            or groups[[TARGET, "role", "cv_validation_fold"]].nunique().to_numpy().max() != 1
            or cohort[TARGET].nunique() != 24):
        raise ValueError("Each of the 24 inferred groups must contain 20 images in one partition/fold.")
    if cohort.loc[train, "inferred_plot_group"].nunique() != 19:
        raise ValueError("Expected 19 training groups and five held-out groups.")
    return dict(images=480, train_images=380, test_images=100, inferred_groups=24,
                train_groups=19, test_groups=5, validation_fold_sizes=[80, 80, 80, 80, 60],
                fit_fold_sizes=[300, 300, 300, 300, 320], images_per_group=20,
                original_plot_ids_available=False, group_definition="Distinct GrainWeight values")


def verify_hash(name: str, actual: str) -> None:
    if actual != DATA_SHA256[name]:
        raise ValueError(f"{name} does not match the paper data. Expected SHA256 "
                         f"{DATA_SHA256[name]}, got {actual}.")


def check_processed(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    design_path, cohort_path = data_dir / "X.npy", data_dir / "cohort.csv"
    if not design_path.is_file() or not cohort_path.is_file():
        raise FileNotFoundError(f"Expected X.npy and cohort.csv in {data_dir}.")
    cohort = pd.read_csv(cohort_path, dtype={"ImageId": str})
    summary = validate_cohort(cohort)
    design = np.load(design_path, mmap_mode="r", allow_pickle=False)
    if design.shape != (480, *SHAPE) or design.dtype != np.float32:
        raise ValueError("Expected float32 X.npy with shape (480, 24, 176, 102).")
    minimum, maximum = np.inf, -np.inf
    for image in design:
        if not np.isfinite(image).all():
            raise ValueError("The processed design contains nonfinite values.")
        minimum = min(minimum, float(image.min()))
        maximum = max(maximum, float(image.max()))
    if minimum < 0 or maximum > 65535:
        raise ValueError("Processed data must retain unscaled uint16 intensity units.")
    summary.update(shape=list(design.shape), dtype=str(design.dtype), finite=True,
                   minimum=minimum, maximum=maximum,
                   sha256={"X.npy": sha256(design_path), "cohort.csv": sha256(cohort_path)})
    for name, actual in summary["sha256"].items():
        verify_hash(name, actual)
    return cohort, summary


def make_cohort(metadata: pd.DataFrame) -> pd.DataFrame:
    """Keep the original metadata order, group split, and per-group sampling."""
    metadata = metadata.copy()
    required = ["ImageId", TARGET, "Fertilizer", *CULTIVARS]
    if len(metadata) != 1590 or not set(required).issubset(metadata.columns):
        raise ValueError("Raw train.csv must contain all 1590 original rows and cultivar/fertilizer columns.")
    if metadata[required].isna().any().any():
        raise ValueError("Missing original training metadata.")
    metadata["ImageId"] = metadata["ImageId"].astype(str).str.zfill(5)
    if metadata.ImageId.duplicated().any() or not metadata.ImageId.str.fullmatch(r"\d{5}").all():
        raise ValueError("Invalid or duplicate original image identifiers.")
    group_values = metadata[TARGET].to_numpy()
    unique_groups = np.unique(group_values)
    levels = metadata[CULTIVARS].to_numpy()
    if len(unique_groups) != 24 or not np.isfinite(group_values.astype(float)).all():
        raise ValueError("Expected 24 finite plot-level GrainWeight values.")
    if not np.isin(levels, [0, 1]).all() or not np.all(levels.sum(axis=1) == 1):
        raise ValueError("Expected the four original one-hot cultivar columns.")
    cultivar, fertilizer = levels.argmax(axis=1), metadata.Fertilizer.to_numpy()
    if len(set(fertilizer)) != 3:
        raise ValueError("Expected three fertilizer levels.")
    splitter = GroupShuffleSplit(n_splits=10000, test_size=5, random_state=SEED)
    for train, test in splitter.split(metadata, groups=group_values):
        if (300 <= len(test) <= 330
                and all(len(set(cultivar[ix])) == 4 and len(set(fertilizer[ix])) == 3
                        for ix in (train, test))):
            break
    else:
        raise ValueError("No group split meets the original sample-count and metadata-coverage rules.")
    folds = np.zeros(len(metadata), dtype=int)
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, valid) in enumerate(splitter.split(train, groups=group_values[train]), 1):
        folds[train[valid]] = fold
    cohort = metadata[["ImageId", TARGET]].copy()
    cohort["inferred_plot_group"] = metadata[TARGET].map(
        {value: f"yield_group_{i + 1:02d}" for i, value in enumerate(unique_groups)})
    cohort["role"] = np.where(folds > 0, "train", "test")
    cohort["cv_validation_fold"] = folds
    selected = []
    for role, seed in (("train", SEED), ("test", SEED + 1)):
        rng = np.random.default_rng(seed)
        for _, group in cohort.loc[cohort.role.eq(role)].groupby("inferred_plot_group", sort=True):
            selected.extend(rng.choice(group.index.to_numpy(), size=20, replace=False))
    cohort = cohort.loc[sorted(selected)].reset_index(drop=True)
    validate_cohort(cohort)
    return cohort


def zip_layout(archive: zipfile.ZipFile) -> tuple[str, set[str]]:
    """Accept train.csv at the ZIP root or beneath one containing directory."""
    names = [member.filename for member in archive.infolist() if not member.is_dir()]
    candidates = [name for name in names if PurePosixPath(name).name == "train.csv"
                  and len(PurePosixPath(name).parts) in (1, 2)
                  and not name.startswith("__MACOSX/")]
    if len(candidates) != 1:
        raise ValueError("ZIP must contain one train.csv at its root or in one outer directory.")
    member = candidates[0]
    if len(names) != len(set(names)):
        raise ValueError("ZIP contains duplicate member names.")
    return member.removesuffix("train.csv"), set(names)


def read_tensor(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    """Decode one TIFF in memory; do not extract a second raw-data tree."""
    # TIFF frame seeking needs a seekable stream. Only one image is buffered.
    with archive.open(member) as source:
        buffer = io.BytesIO(source.read())
    with Image.open(buffer) as image:
        if image.size != (352, 48) or image.n_frames != 204 or image.mode != "I;16":
            raise ValueError(f"Unexpected TIFF format in {member}.")
        bands = np.empty((204, 48, 352), dtype=np.uint16)
        for band in range(204):
            image.seek(band)
            frame = np.asarray(image)
            if frame.shape != (48, 352) or frame.dtype != np.uint16:
                raise ValueError(f"Unexpected TIFF frame {band} in {member}.")
            bands[band] = frame
    tensor = bands.transpose(1, 2, 0)
    # Match the historical axis and reduction order, including zero background.
    return tensor.reshape(24, 2, 176, 2, 102, 2).mean(
        axis=(1, 3, 5), dtype=np.float64).astype(np.float32)


def build(raw: Path, output: Path) -> dict:
    if not raw.is_file():
        raise FileNotFoundError(f"Supply the original HyperLeaf2024 ZIP with --raw-zip. Missing {raw}")
    # The repository may already contain cohort.csv. Never replace an existing file.
    for name in DATA_SHA256:
        path = output / name
        if path.is_symlink() or (path.exists() and
                                 (not path.is_file() or sha256(path) != DATA_SHA256[name])):
            raise FileExistsError(f"Conflicting file {path}. Use a different --output-dir.")

    with zipfile.ZipFile(raw) as archive:
        prefix, names = zip_layout(archive)
        metadata_bytes = archive.read(prefix + "train.csv")
        train_hash = hashlib.sha256(metadata_bytes).hexdigest()
        if train_hash != SOURCE_TRAIN_SHA256:
            print("Warning: train.csv differs from the original. Both outputs must still "
                  "match the paper hashes.", file=sys.stderr)
        metadata = pd.read_csv(io.BytesIO(metadata_bytes), dtype={"ImageId": str})
        cohort = make_cohort(metadata)
        # Fix the line ending so the same cohort has the same bytes on Windows.
        csv_bytes = cohort.to_csv(index=False, lineterminator="\n").encode("utf-8")
        verify_hash("cohort.csv", hashlib.sha256(csv_bytes).hexdigest())
        members = [f"{prefix}images/{image_id}.tiff" for image_id in cohort.ImageId]
        missing = [member for member in members if member not in names]
        if missing:
            raise ValueError(f"ZIP is missing {len(missing)} selected TIFF files, first: {missing[0]}")

        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output, prefix=".hyperleaf-") as tmp:
            stage = Path(tmp)
            (stage / "cohort.csv").write_bytes(csv_bytes)
            design = np.lib.format.open_memmap(stage / "X.npy", mode="w+", dtype="<f4",
                                               shape=(len(cohort), *SHAPE))
            try:
                for index, member in enumerate(members, 1):
                    design[index - 1] = read_tensor(archive, member)
                    if index % 20 == 0:
                        print(f"Processed {index}/{len(cohort)} TIFF images", file=sys.stderr, flush=True)
                design.flush()
            finally:
                del design
            _, checked = check_processed(stage)
            # Link only fully verified files. A concurrent write cannot be overwritten.
            created = []
            for name in ("cohort.csv", "X.npy"):
                try:
                    os.link(stage / name, output / name)
                except FileExistsError:
                    verify_hash(name, sha256(output / name))
                else:
                    created.append(name)
    return dict(processed_inputs=checked, train_csv_sha256=train_hash,
                train_csv_matches_historical_sha256=train_hash == SOURCE_TRAIN_SHA256,
                created=created)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-zip", type=Path, default=HERE / "data/raw/HyperLeaf2024.zip")
    parser.add_argument("--output-dir", type=Path, default=HERE / "data",
                        help="Directory used by run.py, analyze.py and plot.py by default.")
    parser.add_argument("--reference-data", type=Path,
                        help="Optionally verify a separate copy against the same paper hashes.")
    parser.add_argument("--check-only", "--dry-run", action="store_true",
                        help="Verify --reference-data or --output-dir without reading the ZIP.")
    args = parser.parse_args(argv)
    output = args.output_dir.expanduser().resolve()
    reference = args.reference_data.expanduser().resolve() if args.reference_data else None
    try:
        if args.check_only:
            target = reference or output
            _, checked = check_processed(target)
            report = dict(command="check-only", data_dir=str(target), processed_inputs=checked)
        else:
            if reference:
                check_processed(reference)
            raw = args.raw_zip.expanduser().resolve()
            report = dict(command="build", raw_zip=str(raw), output_dir=str(output),
                          reference_data=str(reference) if reference else None, **build(raw, output))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    report["status"] = "passed"
    report["versions"] = {name: importlib.metadata.version(name)
                          for name in ("numpy", "pandas", "scikit-learn", "Pillow")}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
