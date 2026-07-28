import gc
import os
import sys

# 1. Принудительно подключаем CUDA/cuDNN DLL для Windows & GTX 1060
for folder in ["cublas", "cudnn"]:
    for sub in ["bin", "lib"]:
        p = os.path.join(
            sys.prefix, "Lib", "site-packages", "nvidia", folder, sub
        )
        if os.path.exists(p):
            os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(p)

import torch
from faster_whisper import WhisperModel


def run_whisper_step(video_path: str):
    print(f"[ASR] Запуск Faster-Whisper для файла: {video_path}")

    # 2. Инициализация модели с оптимальным параметром compute_type для GTX 1060
    model = WhisperModel("medium", device="cuda", compute_type="int8_float32")

    # 3. Транскрипция с извлечением таймкодов
    segments, info = model.transcribe(video_path, beam_size=5)

    print(
        f"[ASR] Язык определен: {info.language} (вероятность: {info.language_probability:.2f})"
    )

    extracted_segments = []
    for segment in segments:
        text = segment.text.strip()
        print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {text}")
        extracted_segments.append(
            {"start": segment.start, "end": segment.end, "text": text}
        )

    # 4. Выгрузка модели из VRAM (ADR-0008)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[ASR] Модель Whisper выгружена из VRAM.")
    return extracted_segments


if __name__ == "__main__":
    TEST_FILE = "test.mp4"

    if os.path.exists(TEST_FILE):
        results = run_whisper_step(TEST_FILE)
    else:
        print(
            f"Файл {TEST_FILE} не найден в текущей папке! Положите видео в E:\\translate in real time\\"
        )