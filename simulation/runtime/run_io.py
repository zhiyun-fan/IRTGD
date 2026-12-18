"""Shared-algorithm provenance and non-overwriting output for archived runs."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
ALGORITHM_SHA256 = "2bb2440d24f1a128402dd069eb438dadcf95ae25fe433af634246d03664f8c6d"


def validate_algorithm(algorithm):
    path = Path(algorithm.__file__).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = (HERE.parent.parent / "algorithms" / "functions.py").resolve()
    if path != expected or digest != ALGORITHM_SHA256:
        raise ValueError("Expected formal/algorithms/functions.py with the archived current-state Gram hash")
    return digest


def provenance(driver, algorithm):
    digest = validate_algorithm(algorithm)
    names = (driver, "exp_runtime.sh", "run_io.py")
    if driver == "exp_runtime.py":
        names += ("timing.py",)
    return {
        "iht_rule": "current_state_gram",
        "qr_every": 0,
        "algorithm_sha256": digest,
        "source_sha256": {**{name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                             for name in names},
                          "../../algorithms/functions.py": digest},
    }


def default_output(experiment):
    batch = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    if batch is not None and not batch.isdigit():
        raise ValueError("Slurm job ID must contain digits only")
    return HERE / "runs" / (batch or "manual") / "result"


def validate_output(directory):
    directory = Path(directory).expanduser().resolve()
    official = (HERE / "result").resolve()
    if directory == official or official in directory.parents:
        raise ValueError("The archived result directory is read-only; choose runs/.../result or another fresh directory")
    if directory == HERE or directory in HERE.parents:
        raise ValueError("Choose a dedicated output directory, not an archive directory")
    return directory


def task_reps(task_id):
    if not 0 <= task_id < 100:
        raise ValueError("task_id must be in 0..99")
    return [2 * task_id, 2 * task_id + 1]


@contextmanager
def exclusive_lock(path):
    """Claim a task once; completed or interrupted tasks require a fresh run directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        stream = path.open("x+")
    except FileExistsError as exc:
        raise RuntimeError(f"Task has already been started; choose a fresh output directory: {path}") from exc
    with stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing this task: {path}") from exc
        try:
            stream.write(str(os.getpid()) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def atomic_json(path, value):
    path = Path(path)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        # Atomic creation without replacing an existing result, even after a race.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_config(directory, settings):
    # Different array tasks may start together. Wait only for this short metadata write.
    directory = validate_output(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".config.lock").open("a+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        path = directory / "config.json"
        if path.exists():
            if json.loads(path.read_text())["settings"] != settings:
                raise ValueError("Output directory contains different experiment settings or source hashes")
        else:
            atomic_json(path, {"settings": settings})
