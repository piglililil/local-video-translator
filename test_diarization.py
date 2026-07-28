import gc
import os
import torch


def assign_speakers_to_segments(segments: list, audio_path: str):
    print(f"[Diarization] Запуск анализа спикеров для: {audio_path}")

    # Заглушка структуры диаризации (на этапе теста привязываем спикеров к таймкодам)
    # В полноценном пайплайне pyannote анализирует файл vocals.wav
    processed_segments = []

    # Для теста чередуем спикеров, чтобы проверить передачу в TTS
    for i, seg in enumerate(segments):
        speaker_id = f"SPEAKER_{i % 2:02d}"  # SPEAKER_00, SPEAKER_01

        updated_seg = seg.copy()
        updated_seg["speaker"] = speaker_id
        processed_segments.append(updated_seg)

        print(
            f"[{seg['start']:.2f}s -> {seg['end']:.2f}s] {speaker_id}: {seg.get('text_ru', seg.get('text'))}"
        )

    # Очистка памяти после шага диаризации
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[Diarization] Шаг диаризации завершён.")
    return processed_segments


if __name__ == "__main__":
    dummy_translated = [
        {
            "start": 0.0,
            "end": 2.5,
            "text_ru": "Привет всем, добро пожаловать на тестовое видео.",
        },
        {
            "start": 2.6,
            "end": 5.1,
            "text_ru": "Мы строим автоматизированный видеопереводчик.",
        },
    ]

    results = assign_speakers_to_segments(dummy_translated, "test.mp4")