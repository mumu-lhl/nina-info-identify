"""Task configuration registry."""

from __future__ import annotations

from nina.types import TaskConfig

_TASKS: dict[str, TaskConfig] = {}


def register_task(task: TaskConfig) -> TaskConfig:
    """Register a task configuration by name."""
    _TASKS[task.name] = task
    return task


def get_task(name: str) -> TaskConfig:
    """Look up a registered task by name."""
    if name not in _TASKS:
        available = ", ".join(sorted(_TASKS))
        raise KeyError(f"Unknown task {name!r}. Available tasks: {available}")
    return _TASKS[name]


def list_tasks() -> list[TaskConfig]:
    """List all registered tasks sorted by name."""
    return [_TASKS[k] for k in sorted(_TASKS)]
