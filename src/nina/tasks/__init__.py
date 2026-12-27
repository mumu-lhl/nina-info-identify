"""Built-in task definitions."""

from __future__ import annotations

from nina.tasks import spam as _spam  # noqa: F401
from nina.tasks.base import get_task, list_tasks, register_task

__all__ = ["get_task", "list_tasks", "register_task"]
