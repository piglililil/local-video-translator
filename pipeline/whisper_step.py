"""Шаг 2: Распознавание речи (Faster-Whisper ASR)."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from pipeline.config import Config
from pipeline.vram import unload_vram

logger = logging.getLogger(__name__)


def step_whisper(
    vocals_file: str,
    language: Optional[str] = None,
    cfg: Config | None = None,
) -> List[Dict[str, Any]]:
    """Распознаёт речь из аудиофайла и возвращает сегменты с таймкодами.

    Args:
        vocals_file: Путь к WAV-файлу с вокалом.
        language: Код языка (``'en'``, ``'ja'`` и т.д.) или ``None``/``'auto'``.
        cfg: Конфигурация пайплайна.

    Returns:
        Список словарей ``{"start": float, "end": float, "text_en": str}``.
    """
    if cfg is None:
        cfg = Config()

    from faster_whisper import WhisperModel

    logger.info("[2/5 Whisper] Загрузка модели '%s'...", cfg.whisper_model_size)
    t0 = time.perf_counter()
    model: WhisperModel | None = None

    try:
        model = WhisperModel(
            cfg.whisper_model_size,
            device=cfg.device,
            compute_type=cfg.whisper_compute_type,
        )

        kwargs: Dict[str, Any] = {
            "beam_size": cfg.whisper_beam_size,
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": cfg.whisper_vad_min_silence_ms},
        }
        if language and language.lower() != "auto":
            kwargs["language"] = language.lower()

        segments_iter, info = model.transcribe(vocals_file, **kwargs)

        extracted: List[Dict[str, Any]] = []
        try:
            for seg in segments_iter:
                text = seg.text.strip()
                logger.info("  [%.2fs -> %.2fs] %s", seg.start, seg.end, text)
                extracted.append(
                    {"start": seg.start, "end": seg.end, "text_en": text}
                )
        except Exception as exc:
            logger.warning("Предупреждение при распознавании сегментов Whisper: %s", exc)
            if not extracted:
                raise exc

        elapsed = time.perf_counter() - t0
        logger.info(
            "[2/5 Whisper] Распознано %d сегментов за %.1f сек",
            len(extracted), elapsed,
        )
        return extracted
    finally:
        unload_vram(model)
