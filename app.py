"""Gradio Web UI для видеопереводчика."""

from __future__ import annotations

import gradio as gr

import time

from pipeline.config import Config, setup_cuda_paths, setup_logging, setup_windows_encoding
from pipeline.demucs_step import step_demucs
from pipeline.mux_step import step_mux
from pipeline.translate_step import step_translate
from pipeline.tts_step import step_tts
from pipeline.whisper_step import step_whisper

# Инициализация
setup_windows_encoding()
setup_cuda_paths()
setup_logging()


def process_video(
    video_file: str | dict | gr.File,
    whisper_model: str = "medium",
    tts_voice: str = "ru-RU-DmitryNeural",
    progress: gr.Progress = gr.Progress(),
) -> tuple[str, str]:
    """Обрабатывает видео через пайплайн, замеряет время каждого шага и выводит детали.

    Returns:
        Кортеж (путь_к_видео, markdown_отчет).
    """
    cfg = Config()
    cfg.whisper_model_size = whisper_model
    cfg.default_voice = tts_voice

    # Извлечение пути к файлу
    if isinstance(video_file, str):
        video_path = video_file
    elif hasattr(video_file, "name"):
        video_path = video_file.name
    elif isinstance(video_file, dict) and "name" in video_file:
        video_path = video_file["name"]
    else:
        video_path = str(video_file)

    t_start = time.perf_counter()

    # 1. Demucs
    progress(0.0, desc="[1/5] Demucs: Разделение аудио")
    t1 = time.perf_counter()
    vocals, no_vocals = step_demucs(video_path, cfg=cfg)
    t1_elapsed = time.perf_counter() - t1

    # 2. Whisper
    progress(0.2, desc=f"[2/5] Whisper ({whisper_model}): Распознавание")
    t2 = time.perf_counter()
    segments = step_whisper(vocals, cfg=cfg)
    t2_elapsed = time.perf_counter() - t2

    # 3. Translate
    progress(0.4, desc="[3/5] NMT: Перевод на русский")
    t3 = time.perf_counter()
    translated = step_translate(segments, cfg=cfg)
    t3_elapsed = time.perf_counter() - t3

    # 4. TTS
    clean_voice = tts_voice.split(" ")[0]
    progress(0.6, desc="[4/5] TTS: Синтез дубляжа")
    t4 = time.perf_counter()
    speech = step_tts(translated, voice=clean_voice, vocals_path=vocals, cfg=cfg)
    t4_elapsed = time.perf_counter() - t4

    # 5. FFmpeg
    progress(0.8, desc="[5/5] FFmpeg: Сведение видео")
    t5 = time.perf_counter()
    output_path = cfg.output_video
    step_mux(video_path, no_vocals, speech, output_video=output_path, cfg=cfg)
    t5_elapsed = time.perf_counter() - t5

    t_total = time.perf_counter() - t_start
    progress(1.0, desc="✅ Готово!")

    # Формирование отчета
    report = f"""### 📊 Статистика и тайминги выполнения

| Этап | Затраченное время | Детали |
|---|---|---|
| **1. Demucs** (Разделение аудио) | `{t1_elapsed:.1f} сек` | Вокал + Фоновая музыка |
| **2. Whisper** (Распознавание) | `{t2_elapsed:.1f} сек` | Модель: `{whisper_model}`, Сегментов: `{len(segments)}` |
| **3. Перевод** (Helsinki-NLP) | `{t3_elapsed:.1f} сек` | EN → RU |
| **4. TTS** (Озвучка) | `{t4_elapsed:.1f} сек` | Голос: `{tts_voice}` |
| **5. FFmpeg** (Сведение) | `{t5_elapsed:.1f} сек` | Вшивание без перекодирования |
| **⏱️ Итоговое время** | **`{t_total:.1f} сек`** | Успешно обработано! |

#### 📝 Распознанный и переведенный текст:
"""
    for i, seg in enumerate(translated, 1):
        report += f"\n**{i}. [{seg['start']:.2f}s -> {seg['end']:.2f}s]**\n"
        report += f"* EN: `{seg.get('text_en', '')}`\n"
        report += f"* RU: **{seg.get('text_ru', '')}**\n"

    return output_path, report


demo = gr.Interface(
    fn=process_video,
    inputs=[
        gr.Video(label="📹 Загрузить видео"),
        gr.Dropdown(
            choices=["tiny", "base", "small", "medium", "large-v3"],
            value="medium",
            label="⚙️ Модель Whisper (ASR)",
        ),
        gr.Dropdown(
            choices=[
                "ru-RU-DmitryNeural (Мужской)",
                "ru-RU-SvetlanaNeural (Женский)",
                "ru-RU-ValeryNeural (Мужской)",
            ],
            value="ru-RU-DmitryNeural (Мужской)",
            label="🗣️ Голос дубляжа (TTS)",
        ),
    ],
    outputs=[
        gr.Video(label="🎬 Результат дубляжа"),
        gr.Markdown(label="📊 Подробный отчёт и тайминги"),
    ],
    title="🎬 Local AI Video Translator & Dubbing",
    description="Автоматический перевод и дубляж видео с точными таймингами и выбор моделей.",
)

if __name__ == "__main__":
    demo.launch()
