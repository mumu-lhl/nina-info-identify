"""nina: lightweight multilingual information classification framework."""

from nina.predict import NinaPredictor
from nina.tasks import get_task, list_tasks, register_task
from nina.types import DatasetRecord, Prediction, TaskConfig

__version__ = "0.1.0"

__all__ = [
    "DatasetRecord",
    "NinaPredictor",
    "Prediction",
    "TaskConfig",
    "__version__",
    "get_task",
    "list_tasks",
    "register_task",
]
