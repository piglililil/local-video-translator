"""Шаг 3: Машинный перевод (Helsinki-NLP / MarianMT)."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from pipeline.config import Config
from pipeline.vram import unload_vram

logger = logging.getLogger(__name__)


def step_translate(
    segments: List[Dict[str, Any]],
    src_lang: str = "en",
    cfg: Config | None = None,
) -> List[Dict[str, Any]]:
    """Переводит текст сегментов на русский язык.

    Args:
        segments: Список сегментов из ``step_whisper``.
        src_lang: Код исходного языка (``'en'``, ``'de'``, …).
        cfg: Конфигурация пайплайна.

    Returns:
        Копия сегментов с добавленным ключом ``text_ru``.
    """
    if cfg is None:
        cfg = Config()

    from transformers import MarianMTModel, MarianTokenizer

    if not src_lang or src_lang.lower() == "auto":
        src_lang = "en"

    model_name = cfg.translation_model_name(src_lang)
    logger.info("[3/5 Translate] Загрузка модели '%s'...", model_name)
    t0 = time.perf_counter()

    model = None
    tokenizer = None

    try:
        try:
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(
                model_name, use_safetensors=True
            ).to(cfg.device)
        except Exception as exc:
            logger.warning(
                "Не удалось загрузить %s (%s), пробую fallback %s",
                model_name, exc, cfg.translation_fallback_model,
            )
            model_name = cfg.translation_fallback_model
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(
                model_name, use_safetensors=True
            ).to(cfg.device)

        translated: List[Dict[str, Any]] = []
        for seg in segments:
            inputs = tokenizer(
                seg["text_en"],
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(cfg.device)
            tokens = model.generate(**inputs)
            text_ru = tokenizer.decode(tokens[0], skip_special_tokens=True)

            seg_copy = seg.copy()
            seg_copy["text_ru"] = text_ru
            translated.append(seg_copy)
            logger.info("  RU: %s", text_ru)

        elapsed = time.perf_counter() - t0
        logger.info(
            "[3/5 Translate] Переведено %d сегментов за %.1f сек",
            len(translated), elapsed,
        )
        return translated
    finally:
        unload_vram(model, tokenizer)
