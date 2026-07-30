"""
Local Video Translator & Dubbing — главный оркестратор пайплайна.

Запуск:
    python main_pipeline.py                         # по умолчанию test.mp4
    python main_pipeline.py path/to/video.mp4       # произвольный файл
"""

from __future__ import annotations

import os
import sys
import time

# --- Инициализация (до любых GPU-импортов) ---
from pipeline.config import Config, setup_cuda_paths, setup_logging, setup_windows_encoding

setup_windows_encoding()
setup_cuda_paths()

import logging

from pipeline.demucs_step import step_demucs
from pipeline.mux_step import step_mux
from pipeline.translate_step import step_translate
from pipeline.tts_step import step_tts
from pipeline.whisper_step import step_whisper

logger = logging.getLogger("pipeline")


def run_pipeline(
    input_video: str,
    output_video: str | None = None,
    cfg: Config | None = None,
) -> str:
    """Запускает полный конвейер: Demucs → Whisper → Translate → TTS → FFmpeg.

    Args:
        input_video: Путь к исходному видеофайлу.
        output_video: Путь для итогового файла (по умолчанию из Config).
        cfg: Конфигурация пайплайна.

    Returns:
        Путь к итоговому переведённому видео.
    """
    if cfg is None:
        cfg = Config()
    if output_video is None:
        output_video = cfg.output_video

    setup_logging(cfg.log_level)

    logger.info("=" * 60)
    logger.info("Старт пайплайна: %s → %s", input_video, output_video)
    logger.info("Устройство: %s", cfg.device)
    logger.info("=" * 60)

    t_total = time.perf_counter()

    # 1. Demucs: разделение вокала и музыки
    vocals, no_vocals = step_demucs(input_video, cfg=cfg)

    # 2. Whisper: распознавание речи
    segments = step_whisper(vocals, cfg=cfg)

    # 3. Helsinki-NLP: перевод на русский
    translated_segments = step_translate(segments, cfg=cfg)

    # 4. Edge-TTS: синтез русского дубляжа
    russian_speech = step_tts(
        translated_segments,
        vocals_path=vocals,
        cfg=cfg,
    )

    if russian_speech is None:
        logger.error("TTS не вернул аудиофайл — сведение невозможно.")
        sys.exit(1)

    # 5. FFmpeg: финальное сведение
    result = step_mux(
        input_video,
        no_vocals,
        russian_speech,
        output_video=output_video,
        cfg=cfg,
    )

    elapsed_total = time.perf_counter() - t_total
    logger.info("=" * 60)
    logger.info("✅ ГОТОВО! %s (общее время: %.1f сек)", result, elapsed_total)
    logger.info("=" * 60)

    return result


# ==========================================
# ТОЧКА ВХОДА
# ==========================================
if __name__ == "__main__":
    input_file = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"

    if not os.path.exists(input_file):
        print(f"Ошибка: Файл '{input_file}' не найден!")
        sys.exit(1)

    run_pipeline(input_file)