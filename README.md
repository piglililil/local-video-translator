# 🎬 Local Video Translator & Dubbing (VOD)

Локальное Python-приложение для автоматического перевода и дубляжа видеофайлов (аниме, сериалы, фильмы) с сохранением оригинальной фоновой музыки и шумов.

Проект разработан с учётом работы на ограниченном аппаратном обеспечении (подходит для GPU с 6 ГБ VRAM уровня GTX 1060).

---

## 🛠 Технологический стек

* **Demucs (`htdemucs`)** — разделение аудиодорожки на вокал и фоновую музыку.
* **Faster-Whisper (`medium`)** — автоматическое распознавание речи (ASR) и извлечение таймкодов фраз.
* **Helsinki-NLP (`opus-mt-en-ru`)** — локальный перевод текста с английского на русский.
* **Edge-TTS / PyDub** — синтез речи (TTS) с автоматическим тайм-стретчингом под длительность оригинала.
* **FFmpeg** — мультиплексирование и сборка итогового видеофайла без перекодирования видеопотока.

---

## 📋 Требования к системе

* **ОС:** Windows 10/11
* **GPU:** NVIDIA (минимум 6 ГБ VRAM, протестировано на GTX 1060 Max-Q)
* **Python:** 3.10+
* **Утилиты:** Установленный и добавленный в `PATH` **FFmpeg**

---

## 🚀 Быстрый старт

### 1. Подготовка окружения

```cmd
cd "E:\translate in real time"
python -m venv env
env\Scripts\activate
```

### 2. Установка зависимостей

```cmd
# PyTorch с CUDA 12.1
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Основные зависимости
pip install -r requirements.txt
```

### 3. Запуск перевода

```cmd
# По умолчанию обрабатывает test.mp4
python main_pipeline.py

# Или указать конкретный файл
python main_pipeline.py path/to/video.mp4
```

### 4. Web-интерфейс (Gradio)

```cmd
python app.py
```

---

## 🔄 Как работает конвейер (Pipeline)

1. **[1/5] Demucs:** Разделяет видео на `vocals.wav` (голос) и `no_vocals.wav` (музыка/эффекты).
2. **[2/5] Whisper:** Анализирует `vocals.wav` и извлекает таймкоды каждой фразы.
3. **[3/5] Helsinki-NLP:** Переводит распознанные фразы на русский язык.
4. **[4/5] Edge-TTS + PyDub:** Генерирует русские реплики и подгоняет их по скорости под время оригинала.
5. **[5/5] FFmpeg:** Смешивает русский дубляж с фоновой музыкой и вшивает дорожку в итоговое видео `RESULT_translated.mp4`.

> **Примечание по VRAM:** После каждого шага вызывается `unload_vram()` в блоке `finally`, что гарантирует освобождение видеопамяти даже при ошибках (ADR-0008).

---

## 📁 Структура проекта

```
├── pipeline/                    # Модули конвейера
│   ├── __init__.py
│   ├── config.py                # Конфигурация и константы
│   ├── vram.py                  # Управление VRAM (ADR-0008)
│   ├── demucs_step.py           # Шаг 1: Demucs
│   ├── whisper_step.py          # Шаг 2: Faster-Whisper ASR
│   ├── translate_step.py        # Шаг 3: Helsinki-NLP перевод
│   ├── tts_step.py              # Шаг 4: Edge-TTS синтез
│   └── mux_step.py              # Шаг 5: FFmpeg сведение
├── main_pipeline.py             # Точка входа (CLI)
├── app.py                       # Web-интерфейс (Gradio)
├── requirements.txt             # Зависимости
├── archive/legacy_tests/        # Устаревшие standalone-тесты
└── test.mp4                     # Тестовое видео
```

---

## ⚙️ Конфигурация

Все параметры собраны в `pipeline/config.py` в классе `Config`:

```python
from pipeline.config import Config

cfg = Config()
cfg.whisper_model_size = "large-v3"   # Сменить модель Whisper
cfg.device = "cpu"                     # Работа без GPU
cfg.max_speedup = 1.5                  # Лимит ускорения TTS
```
# CodeRabbit Review 
## Audit Date: 30.07.2026 
