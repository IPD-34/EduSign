"""Show the interpreter selected for this test session."""
import sys


def test_interpreter_info():
    print('sys.executable:', sys.executable, flush=True)
    assert sys.executable
