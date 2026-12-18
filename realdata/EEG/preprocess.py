#!/usr/bin/env python3
"""Reconstruct the paper's S1 EEG tensor directly from its original ZIP.

The archived MAT remains the authoritative input for the experiments. This
command writes a separate reconstruction and compares its arrays with that MAT;
different preprocessing libraries can produce small floating-point differences.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import zipfile

# The Morlet pipeline does not need Numba. Disabling its optional JIT avoids
# writing package caches when the archive is used from a read-only installation.
os.environ.setdefault("MNE_USE_NUMBA", "false")

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat


HERE = Path(__file__).resolve().parent
SFREQ = 256.0
N_TIMES = 256
FREQS = np.geomspace(4.0, 40.0, 9)
N_CYCLES = np.clip(FREQS / 2.0, 2.0, 7.0)
TIME_EDGES = np.linspace(0, N_TIMES, 9, dtype=int)
CHANNELS = [
    "FP1", "AF7", "AF1", "FPZ", "FP2", "AF8", "AF2", "AFZ",
    "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6",
    "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6",
    "PO7", "PO1", "O1", "OZ", "POZ", "PO2", "PO8", "O2",
    "F8", "FT8", "T8", "TP8", "P8", "X", "Y", "nd",
]
RTOL = ATOL = 1e-6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_versions() -> dict:
    return {name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "pandas", "mne")}


def subject_members(archive: zipfile.ZipFile) -> list[str]:
    prefix = "raw_eeg_database/eeg_full/"
    members = sorted(name for name in archive.namelist()
                     if name.startswith(prefix) and name.endswith(".tar.gz")
                     and "/" not in name[len(prefix):])
    if len(members) != 122 or len(set(members)) != 122:
        raise ValueError(f"Expected 122 distinct subject archives; found {len(members)}.")
    return members


def read_s1_trials(raw_archive: bytes, expected_subject: str) -> list[np.ndarray]:
    trials = []
    with tarfile.open(fileobj=io.BytesIO(raw_archive), mode="r:gz") as archive:
        # Match the notebook's sorted subject_dir.glob('*.rd.*') after GZ
        # decompression; each trial is parsed with the same pandas reader.
        members = sorted((member for member in archive.getmembers()
                          if member.isfile() and ".rd." in member.name
                          and member.name.endswith(".gz")), key=lambda item: item.name)
        for member in members:
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"Cannot read trial {member.name}.")
            content = gzip.decompress(source.read()).decode("utf-8")
            stream = io.StringIO(content)
            header = [stream.readline() for _ in range(5)]
            if any(line == "" for line in header) or "err" in " ".join(header).lower():
                continue
            match = re.search(r"(co[23][ac]\w+)", header[0])
            if match is None or match.group(1) != expected_subject:
                raise ValueError(f"Inconsistent subject in {member.name}.")
            if "S1 obj" not in header[3]:
                if "S2 match" not in header[3] and "S2 nomatch" not in header[3]:
                    raise ValueError(f"Unknown condition in {member.name}: {header[3].strip()}")
                continue
            frame = pd.read_csv(io.StringIO(content), comment="#", sep=r"\s+",
                                names=["trial", "channel", "sample", "value"], engine="python")
            matrix = frame.pivot(index="channel", columns="sample", values="value")
            matrix = matrix.reindex(index=CHANNELS, columns=np.arange(N_TIMES)).astype(float)
            values = matrix.to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite or missing samples in {member.name}.")
            trials.append(values)
    if not trials:
        raise ValueError(f"No valid S1 trials for {expected_subject}.")
    return trials


def trial_power_bins(trials: list[np.ndarray]) -> np.ndarray:
    from mne.time_frequency import tfr_array_morlet

    epochs = np.stack(trials, axis=0)
    epochs -= epochs.mean(axis=-1, keepdims=True)
    power = tfr_array_morlet(epochs, sfreq=SFREQ, freqs=FREQS,
                            n_cycles=N_CYCLES, output="power", zero_mean=True,
                            n_jobs=1, verbose=False)
    return np.stack([power[..., start:stop].mean(axis=-1)
                     for start, stop in zip(TIME_EDGES[:-1], TIME_EDGES[1:])], axis=-1)


def reconstruct(archive: zipfile.ZipFile, members: list[str]) -> dict:
    tensors, labels, subjects, counts = [], [], [], []
    for number, member in enumerate(members, start=1):
        subject = Path(member).name.removesuffix(".tar.gz")
        trials = read_s1_trials(archive.read(member), subject)
        tensors.append(trial_power_bins(trials).mean(axis=0))
        labels.append(1 if subject[3] == "a" else 0)
        subjects.append(subject)
        counts.append(len(trials))
        print(f"Processed {number}/122: {subject}, S1 trials={len(trials)}", file=sys.stderr, flush=True)
    # Keep the original averaging/log/cast order. Averaging log powers or
    # accumulating trials incrementally would change the archived pipeline.
    features = np.log1p(np.asarray(tensors, dtype=float)).astype(np.float32)
    if features.shape != (122, 64, 9, 8) or not np.isfinite(features).all():
        raise ValueError("Reconstructed features have an unexpected shape or nonfinite values.")
    if np.bincount(labels, minlength=2).tolist() != [45, 77] or sum(counts) != 5477:
        raise ValueError("Expected 45 controls, 77 cases, and 5477 S1 trials.")
    return dict(X=features, y=np.asarray(labels, dtype=np.int64),
                channels=np.asarray(CHANNELS, dtype=object),
                subjects=np.asarray(subjects, dtype=object), n_trials=np.asarray(counts, dtype=np.int64),
                freqs=FREQS, n_cycles=N_CYCLES,
                time_bins=np.asarray([[start, stop - 1] for start, stop in zip(TIME_EDGES[:-1], TIME_EDGES[1:])]),
                time_bin_edges_ms=TIME_EDGES / SFREQ * 1000.0,
                aggregate=np.asarray("mean", dtype=object), log_power=np.asarray(True, dtype=np.bool_))


def compare_mats(candidate: Path, reference: Path) -> dict:
    actual = {key: value for key, value in loadmat(candidate).items() if not key.startswith("__")}
    expected = {key: value for key, value in loadmat(reference).items() if not key.startswith("__")}
    same_keys = actual.keys() == expected.keys()
    schema = {key: dict(shape=actual[key].shape == expected[key].shape,
                        dtype=actual[key].dtype == expected[key].dtype)
              for key in actual.keys() & expected.keys()}
    equal = {key: bool(np.array_equal(actual[key], expected[key]))
             for key in actual.keys() & expected.keys() if key != "X"}
    x, reference_x = actual["X"], expected["X"]
    same_shape = x.shape == reference_x.shape
    difference = np.abs(x.astype(float) - reference_x.astype(float)) if same_shape else None
    allclose = bool(same_shape and np.allclose(x, reference_x, rtol=RTOL, atol=ATOL))
    return dict(passed=bool(same_keys and all(all(row.values()) for row in schema.values())
                            and all(equal.values()) and allclose),
                field_names_equal=same_keys, field_schema=schema, metadata_exact=equal,
                X=dict(shape=list(x.shape), dtype=str(x.dtype), finite=bool(np.isfinite(x).all()),
                       exact=bool(np.array_equal(x, reference_x)), allclose=allclose,
                       rtol=RTOL, atol=ATOL,
                       max_absolute_error=float(difference.max()) if same_shape else None,
                       mean_absolute_error=float(difference.mean()) if same_shape else None,
                       different_elements=int(np.count_nonzero(difference)) if same_shape else None))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-zip", type=Path, default=HERE / "data/raw_eeg_database.zip")
    parser.add_argument("--reference-mat", type=Path, default=HERE / "data/eeg_tfr_S1_122.mat")
    parser.add_argument("--output-dir", type=Path, default=HERE / "runs/preprocess")
    parser.add_argument("--check-only", "--dry-run", action="store_true",
                        help="Check the ZIP inventory, reference metadata, and dependencies without reconstructing.")
    args = parser.parse_args(argv)
    raw, reference, output_dir = (path.expanduser().resolve()
                                  for path in (args.raw_zip, args.reference_mat, args.output_dir))
    output = output_dir / "eeg_tfr_S1_122.mat"
    if not raw.is_file() or not reference.is_file():
        parser.error("Both the raw ZIP and authoritative reference MAT must exist.")
    if output in (reference, (HERE / "data/eeg_tfr_S1_122.mat").resolve()):
        parser.error("The authoritative input MAT cannot be the reconstruction output.")
    if output.exists() and not args.check_only:
        parser.error(f"Refusing to overwrite existing output: {output}")
    summary = dict(command="check-only" if args.check_only else "reconstruct",
                   raw_zip=str(raw), reference_mat=str(reference), output=str(output),
                   versions=package_versions(),
                   scientific_parameters=dict(sfreq=SFREQ, n_times=N_TIMES, frequencies=FREQS.tolist(),
                       n_cycles=N_CYCLES.tolist(), time_edges=TIME_EDGES.tolist(), n_jobs=1,
                       condition="S1", aggregate="mean trial power, then log1p, then float32"),
                   source_sha256=dict(raw_zip=sha256(raw), reference_mat=sha256(reference)))
    with zipfile.ZipFile(raw) as archive:
        members = subject_members(archive)
        subjects = [Path(member).name.removesuffix(".tar.gz") for member in members]
        metadata = loadmat(reference, variable_names=["subjects", "y", "n_trials"])
        archived_subjects = [str(item.item()) for item in metadata["subjects"].ravel()]
        if subjects != archived_subjects:
            raise ValueError("ZIP subject order does not match the reference MAT.")
        summary["inventory"] = dict(subjects=len(members), subject_order_matches=True,
                                     reference_S1_trials=int(metadata["n_trials"].sum()),
                                     reference_class_counts=np.bincount(metadata["y"].ravel()).tolist())
        if args.check_only:
            print(json.dumps(summary, indent=2))
            return 0
        arrays = reconstruct(archive, members)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents a second concurrent run from replacing
    # an already completed reconstruction.
    with output.open("xb") as stream:
        savemat(stream, arrays)
    summary["output_sha256"] = sha256(output)
    summary["verification"] = compare_mats(output, reference)
    print(json.dumps(summary, indent=2))
    return 0 if summary["verification"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
