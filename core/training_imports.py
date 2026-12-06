"""Keep extraction modules out of a fresh training-venv process."""
from contextlib import contextmanager
from importlib.abc import MetaPathFinder
import sys

BLOCKED = {"cv2", "rtmlib", "onnxruntime"}


class TrainingOnlyFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        # importlib.util.find_spec probes (e.g. torch._dynamo) must not raise.
        # Extraction packages are absent from the training venv, so real imports
        # fail normally. training_process still refuses already-imported packages.
        return None


@contextmanager
def training_process():
    if BLOCKED & set(sys.modules):
        raise RuntimeError("extraction modules already imported; start a fresh training venv process")
    finder = TrainingOnlyFinder()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
