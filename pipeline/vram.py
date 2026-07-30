"""Управление видеопамятью (VRAM) — ADR-0008."""

from __future__ import annotations

import gc
import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


def unload_vram(*models: Any) -> None:
    """Принудительная выгрузка моделей из GPU и очистка VRAM.

    Вызывается в блоке ``finally`` после каждого этапа пайплайна,
    чтобы гарантировать освобождение памяти даже при исключениях.

    Args:
        *models: Объекты моделей для удаления. ``None`` значения игнорируются.
    """
    freed = 0
    for m in models:
        if m is not None:
            del m
            freed += 1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    if freed:
        logger.debug("VRAM очищена, выгружено моделей: %d", freed)
