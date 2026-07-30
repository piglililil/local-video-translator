"""Шаг 4: Синтез речи (Edge-TTS) с тайм-стретчингом."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any, Dict, List, Optional

import edge_tts
from pydub import AudioSegment

from pipeline.config import Config
from pipeline.vram import unload_vram

logger = logging.getLogger(__name__)


async def _generate_single_audio(text: str, voice: str, outfile: str) -> None:
    """Генерирует один аудиофайл через Edge-TTS."""
    comm = edge_tts.Communicate(text, voice)
    await comm.save(outfile)


def step_tts(
    segments: List[Dict[str, Any]],
    voice: str | None = None,
    vocals_path: Optional[str] = None,
    output_speech_path: str = "temp_russian.wav",
    cfg: Config | None = None,
) -> Optional[str]:
    """Генерирует русскую озвучку для переведённых сегментов.

    Использует Edge-TTS для синтеза речи и PyDub для
    тайм-стретчинга, чтобы озвучка укладывалась в тайминги оригинала.

    Args:
        segments: Список сегментов с ключом ``text_ru``.
        voice: Голос Edge-TTS (по умолчанию из Config).
        vocals_path: Путь к оригинальному вокалу (для будущего voice-cloning).
        output_speech_path: Путь для сохранения итоговой аудиодорожки.
        cfg: Конфигурация пайплайна.

    Returns:
        Путь к WAV-файлу с озвучкой или ``None``, если нет валидных сегментов.
    """
    if cfg is None:
        cfg = Config()
    if voice is None:
        voice = cfg.default_voice

    logger.info("[4/5 TTS] Генерация русского дубляжа...")
    t0 = time.perf_counter()

    valid_segments = [s for s in segments if s.get("text_ru", "").strip()]
    if not valid_segments:
        logger.warning("Нет валидных сегментов для озвучки.")
        return None

    total_ms = int((valid_segments[-1]["end"] + 3.0) * 1000)
    combined = AudioSegment.silent(duration=total_ms)
    tts_success_count = 0

    try:
        for i, seg in enumerate(valid_segments):
            start_ms = int(seg["start"] * 1000)
            end_ms = int(seg["end"] * 1000)
            target_duration = max(50, end_ms - start_ms)
            text_ru = seg["text_ru"].strip()

            # Выбор голоса по спикеру (если есть диаризация)
            speaker = seg.get("speaker", "SPEAKER_00")
            seg_voice = cfg.speaker_voices.get(speaker, voice)

            temp_mp3 = f"temp_tts_{i}.mp3"

            logger.info(
                "  [TTS] [%.2fs -> %.2fs] (%s): '%s'",
                seg["start"], seg["end"], speaker, text_ru,
            )

            try:
                # Синтез через Edge-TTS
                asyncio.run(_generate_single_audio(text_ru, seg_voice, temp_mp3))

                speech = AudioSegment.from_file(temp_mp3)

                # Тайм-стретчинг: ускоряем если фраза длиннее окна
                if len(speech) > target_duration and target_duration > 0:
                    speed_ratio = len(speech) / target_duration
                    speech = speech.speedup(
                        playback_speed=min(speed_ratio, cfg.max_speedup)
                    )

                combined = combined.overlay(speech, position=start_ms)
                tts_success_count += 1

            except Exception as exc:
                logger.error("  Ошибка синтеза сегмента %d: %s", i, exc)
            finally:
                if os.path.exists(temp_mp3):
                    os.remove(temp_mp3)

        combined.export(output_speech_path, format="wav")

        elapsed = time.perf_counter() - t0
        logger.info(
            "[4/5 TTS] Синтезировано %d/%d сегментов за %.1f сек",
            tts_success_count, len(valid_segments), elapsed,
        )
        return output_speech_path
    finally:
        unload_vram()  # Очистка на случай будущих GPU-моделей TTS
