"""Централизованная конфигурация проекта."""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Dict

import torch


@dataclass
class Config:
    """Все настраиваемые параметры пайплайна в одном месте."""

    # --- Пути ---
    demucs_output_dir: str = "temp_demucs"
    output_video: str = "RESULT_translated.mp4"

    # --- Модели ---
    whisper_model_size: str = "medium"
    whisper_compute_type: str = "int8"
    whisper_beam_size: int = 5
    whisper_vad_min_silence_ms: int = 500
    translation_model_template: str = "Helsinki-NLP/opus-mt-{src}-ru"
    translation_fallback_model: str = "Helsinki-NLP/opus-mt-en-ru"

    # --- CUDA ---
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # --- TTS ---
    default_voice: str = "ru-RU-DmitryNeural"
    max_speedup: float = 1.35
    speaker_voices: Dict[str, str] = field(
        default_factory=lambda: {
            "SPEAKER_00": "ru-RU-DmitryNeural",
            "SPEAKER_01": "ru-RU-SvetlanaNeural",
        }
    )

    # --- Логирование ---
    log_level: str = "INFO"

    def translation_model_name(self, src_lang: str = "en") -> str:
        """Возвращает имя модели перевода для указанного исходного языка."""
        return self.translation_model_template.format(src=src_lang.lower())


def setup_logging(level: str = "INFO") -> None:
    """Настраивает глобальный формат логирования."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


def setup_cuda_paths() -> None:
    """Добавляет CUDA DLL-пути для корректной работы на Windows."""
    if sys.platform != "win32":
        return

    # Системный CUDA
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        dll_path = os.path.join(cuda_path, "bin")
        if os.path.exists(dll_path) and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(dll_path)
            except Exception:
                pass

    # Pip-установленные CUDA библиотеки
    for folder in ["cublas", "cudnn"]:
        for sub in ["bin", "lib"]:
            p = os.path.join(
                sys.prefix, "Lib", "site-packages", "nvidia", folder, sub
            )
            if os.path.exists(p):
                os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(p)
                    except Exception:
                        pass


def setup_windows_encoding() -> None:
    """Исправляет кодировку stdout/stderr на Windows для корректного вывода кириллицы."""
    if sys.platform != "win32":
        return
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
