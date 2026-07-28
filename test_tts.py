import asyncio
import gc
import os
import torch
import edge_tts
from pydub import AudioSegment

# Голоса для спикеров
SPEAKER_VOICES = {
    "SPEAKER_00": "ru-RU-DmitryNeural",  # Мужской голос
    "SPEAKER_01": "ru-RU-SvetlanaNeural",  # Женский голос
}


async def generate_single_audio(
    text: str, voice: str, temp_filename: str
) -> None:
    """Генерация аудиофайла для одной реплики."""
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(temp_filename)


def generate_speech_for_segments(
    segments: list, output_audio: str = "translated_voice.wav"
):
    print("[TTS] Запуск генерации русской речи...")

    # Определяем общую длину по последнему таймкоду
    total_duration_ms = int((segments[-1]["end"] + 2.0) * 1000)
    combined_audio = AudioSegment.silent(duration=total_duration_ms)

    for i, seg in enumerate(segments):
        start_ms = int(seg["start"] * 1000)
        end_ms = int(seg["end"] * 1000)
        target_duration_ms = end_ms - start_ms

        text_ru = seg["text_ru"]
        speaker = seg.get("speaker", "SPEAKER_00")
        voice = SPEAKER_VOICES.get(speaker, "ru-RU-DmitryNeural")

        temp_file = f"temp_seg_{i}.mp3"

        print(
            f"[TTS] Генерация ({speaker}): '{text_ru}' [Цель: {target_duration_ms / 1000:.2f}s]"
        )

        # Синтезируем речь
        asyncio.run(generate_single_audio(text_ru, voice, temp_file))

        # Загружаем сгенерированный звук
        speech_segment = AudioSegment.from_file(temp_file)

        # Если сгенерированная фраза длиннее окна, немного ускоряем её (Time-stretching)
        if len(speech_segment) > target_duration_ms and target_duration_ms > 0:
            speed_ratio = len(speech_segment) / target_duration_ms
            # Ускорение без сильного искажения
            speech_segment = speech_segment.speedup(
                playback_speed=min(speed_ratio, 1.4)
            )

        # Накладываем поверх тишины по нужному таймкоду
        combined_audio = combined_audio.overlay(
            speech_segment, position=start_ms
        )

        # Удаляем временный файл сегмента
        if os.path.exists(temp_file):
            os.remove(temp_file)

    # Сохраняем итоговую аудиодорожку
    combined_audio.export(output_audio, format="wav")
    print(f"[TTS] Успешно! Файл с живым голосом сохранен в: {output_audio}")

    # Очистка памяти (ADR-0008)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return output_audio


if __name__ == "__main__":
    dummy_input = [
        {
            "start": 0.0,
            "end": 2.5,
            "text_ru": "Привет всем, добро пожаловать на тестовое видео.",
            "speaker": "SPEAKER_00",
        },
        {
            "start": 2.6,
            "end": 5.1,
            "text_ru": "Мы строим автоматизированный видеопереводчик.",
            "speaker": "SPEAKER_01",
        },
    ]

    generate_speech_for_segments(dummy_input)