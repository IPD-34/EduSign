"""Keep extraction modules out of a fresh training-venv process."""
from contextlib import contextmanager
from importlib.abc import MetaPathFinder
import sys

BLOCKED = {"cv2", "rtmlib", "onnxruntime"}


class TrainingOnlyFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ImportError(f"{fullname} is extraction-only; use the env_pose subprocess")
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
