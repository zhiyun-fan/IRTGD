"""Shared-algorithm provenance and task locks for the formal rank archive."""
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ALGORITHM_SHA256 = "2bb2440d24f1a128402dd069eb438dadcf95ae25fe433af634246d03664f8c6d"
ALGORITHM_PATH = HERE.parent.parent / "algorithms" / "functions.py"


def load_algorithm():
    """Load the checked shared implementation, independent of the current directory."""
    path = ALGORITHM_PATH.resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != ALGORITHM_SHA256:
        raise ValueError(f"Unexpected shared algorithm hash: {path}")
    spec = importlib.util.spec_from_file_location("rank_archive_functions", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def provenance(driver, algorithm):
    path = Path(algorithm.__file__).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path != ALGORITHM_PATH.resolve() or digest != ALGORITHM_SHA256:
        raise ValueError("Expected formal/algorithms/functions.py with its recorded hash")
    names = (driver, "exp_rank.sh", "run_io.py", "plot.py")
    return {
        "iht_rule": "current_state_gram",
        "qr_every": 0,
        "algorithm_sha256": digest,
        "source_sha256": {
            **{name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names},
            "../../algorithms/functions.py": digest,
        },
    }


def default_output(experiment):
    batch = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    return HERE / "runs" / (batch or "manual") / "result"


def check_output(directory, task_id):
    """Reject the preserved data and any task file already present, before writing."""
    directory = Path(directory).resolve()
    official = (HERE / "result").resolve()
    if directory == official or official in directory.parents:
        raise ValueError(f"The archived result directory is read-only for reruns: {directory}")
    path = directory / f"job_{task_id:03d}.pkl"
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Task result already exists; use a fresh output directory: {path}")
    return directory


def task_reps(task_id):
    if not 0 <= task_id < 100:
        raise ValueError("task_id must be in 0..99")
    return [2 * task_id, 2 * task_id + 1]


@contextmanager
def exclusive_lock(path):
    """Prevent simultaneous writers; a crashed process releases its advisory lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing this task: {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


