"""Turn the pixels of a fixed camera into metres on the floor."""
from .camera import Camera
from .solve import MarksError, Result, read, solve

__version__ = "0.1.0"
__all__ = ["Camera", "MarksError", "Result", "read", "solve"]
