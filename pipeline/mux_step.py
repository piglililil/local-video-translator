"""Шаг 5: Сведение аудио и видео (FFmpeg)."""

from __future__ import annotations

import logging
import os
import subprocess
import time

from pipeline.config import Config

logger = logging.getLogger(__name__)


def step_mux(
    video_file: str,
    bg_music_file: str,
    russian_speech_file: str,
    output_video: str | None = None,
    cfg: Config | None = None,
) -> str:
    """Сводит оригинальное видео, фоновую музыку и русскую озвучку в итоговый файл.

    Args:
        video_file: Путь к оригинальному видео.
        bg_music_file: Путь к фоновой музыке (no_vocals.wav).
        russian_speech_file: Путь к русской озвучке.
        output_video: Путь для итогового файла.
        cfg: Конфигурация пайплайна.

    Returns:
        Путь к итоговому видеофайлу.
    """
    if cfg is None:
        cfg = Config()
    if output_video is None:
        output_video = cfg.output_video

    logger.info("[5/5 FFmpeg] Сведение итогового видео...")
    t0 = time.perf_counter()

    mixed_audio = "temp_mixed_audio.wav"

    try:
        # 1. Микширование фоновой музыки и русского голоса
        cmd_mix = [
            "ffmpeg", "-y",
            "-i", bg_music_file,
            "-i", russian_speech_file,
            "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first[a]",
            "-map", "[a]",
            mixed_audio,
        ]
        subprocess.run(cmd_mix, check=True)

        # 2. Замена аудиодорожки в видео (без перекодирования видеопотока)
        cmd_final = [
            "ffmpeg", "-y",
            "-i", video_file,
            "-i", mixed_audio,
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0",
            output_video,
        ]
        subprocess.run(cmd_final, check=True)

        elapsed = time.perf_counter() - t0
        logger.info(
            "[5/5 FFmpeg] Видео сохранено: %s (%.1f сек)",
            output_video, elapsed,
        )
        return output_video
    finally:
        # Уборка временного микса
        if os.path.exists(mixed_audio):
            os.remove(mixed_audio)
