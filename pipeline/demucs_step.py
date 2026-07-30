"""Шаг 1: Разделение аудио на вокал и фон (Demucs)."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from typing import Tuple

from pipeline.config import Config
from pipeline.vram import unload_vram

logger = logging.getLogger(__name__)


def step_demucs(
    input_file: str,
    cfg: Config | None = None,
) -> Tuple[str, str]:
    """Запускает Demucs для разделения аудиодорожки на вокал и фоновую музыку.

    Args:
        input_file: Путь к входному видеофайлу.
        cfg: Конфигурация пайплайна.

    Returns:
        Кортеж ``(vocals_path, no_vocals_path)``.

    Raises:
        FileNotFoundError: Если Demucs не создал выходные файлы.
    """
    if cfg is None:
        cfg = Config()

    output_dir = cfg.demucs_output_dir
    logger.info("[1/5 Demucs] Начинаю разделение аудио...")
    t0 = time.perf_counter()

    os.makedirs(output_dir, exist_ok=True)

    # Копируем файл с безопасным ASCII-именем (обход Unicode-путей Windows)
    safe_name = "input_video.mp4"
    safe_path = os.path.join(output_dir, safe_name)
    shutil.copy2(input_file, safe_path)

    cmd = [
        "demucs",
        "--two-stems=vocals",
        "-n", "htdemucs",
        "-o", output_dir,
        safe_path,
    ]

    try:
        subprocess.run(cmd, check=True)
    finally:
        unload_vram()  # Demucs использует GPU

    # Поиск выходных файлов рекурсивно
    vocals: str | None = None
    no_vocals: str | None = None
    for root, _dirs, files in os.walk(output_dir):
        for f in files:
            if f == "vocals.wav":
                vocals = os.path.join(root, f)
            elif f == "no_vocals.wav":
                no_vocals = os.path.join(root, f)

    if not vocals or not no_vocals:
        raise FileNotFoundError(f"Demucs не создал выходные файлы в {output_dir}")

    elapsed = time.perf_counter() - t0
    logger.info("[1/5 Demucs] Готово за %.1f сек", elapsed)
    return vocals, no_vocals
