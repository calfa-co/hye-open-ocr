"""Shared test set-up."""

# torch and OpenCV can only be imported once per process: a second import
# raises. Tests that fake paddle or paddleocr with
# mock.patch.dict(sys.modules) drop every module imported inside the block
# when it exits, these two included when they were first imported there (by
# the engines under test), so the next test would fail. Imported here once,
# they stay loaded.
import cv2  # noqa: F401
import torch  # noqa: F401
