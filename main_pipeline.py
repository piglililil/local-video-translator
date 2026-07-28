import asyncio
import gc
import os
import subprocess
import sys
import torch

# 1. Настройка CUDA / DLL путей для Windows
for folder in ["cublas", "cudnn"]:
    for sub in ["bin", "lib"]:
        p = os.path.join(
            sys.prefix, "Lib", "site-packages", "nvidia", folder, sub
        )
        if os.path.exists(p):
            os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(p)

import edge_tts
from faster_whisper import WhisperModel
from pydub import AudioSegment
from transformers import MarianMTModel, MarianTokenizer

SPEAKER_VOICES = {
    "SPEAKER_00": "ru-RU-DmitryNeural",
    "SPEAKER_01": "ru-RU-SvetlanaNeural",
}


def clear_vram():
    """Принудительная очистка VRAM согласно ADR-0008."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ==========================================
# 1. Demucs: Разделение музыки и речи
# ==========================================
def step_demucs(input_file: str, output_dir: str = "temp_demucs"):
    print("\n--- [1/5] Demucs: Выделение вокала и музыки ---")
    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        "demucs",
        "--two-stems=vocals",
        "-n",
        "htdemucs",
        "-o",
        output_dir,
        input_file,
    ]
    subprocess.run(cmd, check=True)

    filename = os.path.splitext(os.path.basename(input_file))[0]
    vocals = os.path.join(output_dir, "htdemucs", filename, "vocals.wav")
    no_vocals = os.path.join(output_dir, "htdemucs", filename, "no_vocals.wav")

    clear_vram()
    return vocals, no_vocals


# ==========================================
# 2. Faster-Whisper: Распознавание речи
# ==========================================
def step_whisper(vocals_file: str):
    print("\n--- [2/5] Whisper: Распознавание английской речи ---")
    model = WhisperModel("medium", device="cuda", compute_type="int8_float32")
    segments, info = model.transcribe(vocals_file, beam_size=5)

    extracted = []
    for seg in segments:
        text = seg.text.strip()
        print(f"  [{seg.start:.2f}s -> {seg.end:.2f}s] {text}")
        extracted.append(
            {"start": seg.start, "end": seg.end, "text_en": text}
        )

    del model
    clear_vram()
    return extracted


# ==========================================
# 3. Helsinki-NLP: Перевод на русский
# ==========================================
def step_translate(segments: list):
    print("\n--- [3/5] Translation: Перевод EN -> RU ---")
    model_name = "Helsinki-NLP/opus-mt-en-ru"
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name, use_safetensors=True).to(
        "cuda"
    )

    translated = []
    for seg in segments:
        inputs = tokenizer(
            seg["text_en"], return_tensors="pt", padding=True, truncation=True
        ).to("cuda")
        tokens = model.generate(**inputs)
        text_ru = tokenizer.decode(tokens[0], skip_special_tokens=True)

        seg_copy = seg.copy()
        seg_copy["text_ru"] = text_ru
        translated.append(seg_copy)
        print(f"  RU: {text_ru}")

    del model
    del tokenizer
    clear_vram()
    return translated


# ==========================================
# 4. Edge-TTS: Озвучка + Тайм-стретчинг
# ==========================================
async def _gen_speech(text, voice, outfile):
    comm = edge_tts.Communicate(text, voice)
    await comm.save(outfile)


def step_tts(segments: list, output_speech_path: str = "temp_russian.wav"):
    print("\n--- [4/5] TTS: Генерация русского дубляжа ---")
    if not segments:
        print("Реплики не найдены!")
        return None

    # Отфильтровываем пустые сегменты
    valid_segments = [s for s in segments if s.get("text_ru", "").strip()]
    if not valid_segments:
        print("Все сегменты перевода пустые!")
        return None

    total_ms = int((valid_segments[-1]["end"] + 3.0) * 1000)
    combined = AudioSegment.silent(duration=total_ms)

    for i, seg in enumerate(valid_segments):
        start_ms = int(seg["start"] * 1000)
        end_ms = int(seg["end"] * 1000)
        target_duration = end_ms - start_ms

        text_ru = seg["text_ru"].strip()
        speaker = f"SPEAKER_{(i % 2):02d}"
        voice = SPEAKER_VOICES.get(speaker, "ru-RU-DmitryNeural")
        temp_mp3 = f"temp_{i}.mp3"

        print(
            f"  [TTS] [{seg['start']:.2f}s -> {seg['end']:.2f}s] {speaker}: '{text_ru}'"
        )

        try:
            asyncio.run(_gen_speech(text_ru, voice, temp_mp3))

            if os.path.exists(temp_mp3) and os.path.getsize(temp_mp3) > 0:
                speech = AudioSegment.from_file(temp_mp3)

                if len(speech) > target_duration and target_duration > 0:
                    speed_ratio = len(speech) / target_duration
                    speech = speech.speedup(playback_speed=min(speed_ratio, 1.4))

                combined = combined.overlay(speech, position=start_ms)

        except Exception as e:
            print(f"  ⚠️ Ошибка синтеза реплики '{text_ru}': {e}")

        finally:
            if os.path.exists(temp_mp3):
                os.remove(temp_mp3)

    combined.export(output_speech_path, format="wav")
    clear_vram()
    return output_speech_path
    
# ==========================================
# 5. FFmpeg: Сведение музыки, голоса и видео
# ==========================================
def step_mux(
    video_file: str,
    bg_music_file: str,
    russian_speech_file: str,
    output_video: str = "translated_output.mp4",
):
    print("\n--- [5/5] FFmpeg: Сведение готового видео ---")

    # Сначала соединяем фоновую музыку и новый русский голос
    mixed_audio = "temp_mixed_audio.wav"
    cmd_mix = [
        "ffmpeg",
        "-y",
        "-i",
        bg_music_file,
        "-i",
        russian_speech_file,
        "-filter_complex",
        "[0:a][1:a]amix=inputs=2:duration=first[a]",
        "-map",
        "[a]",
        mixed_audio,
    ]
    subprocess.run(cmd_mix, check=True)

    # Пришиваем сведение к оригинальному видео (без перекодирования видеопотока)
    cmd_final = [
        "ffmpeg",
        "-y",
        "-i",
        video_file,
        "-i",
        mixed_audio,
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        output_video,
    ]
    subprocess.run(cmd_final, check=True)

    # Уборка временных файлов
    if os.path.exists(mixed_audio):
        os.remove(mixed_audio)

    print(f"\n✅ ГОТОВО! Переведенное видео сохранено как: {output_video}")


# ==========================================
# ТОЧКА ВХОДА
# ==========================================
if __name__ == "__main__":
    INPUT_VIDEO = "test.mp4"

    if not os.path.exists(INPUT_VIDEO):
        print(f"Ошибка: Файл {INPUT_VIDEO} не найден!")
        sys.exit(1)

    # Полный цикл обработки
    vocals, no_vocals = step_demucs(INPUT_VIDEO)
    segments = step_whisper(vocals)
    translated_segments = step_translate(segments)
    russian_speech = step_tts(translated_segments)
    step_mux(INPUT_VIDEO, no_vocals, russian_speech, "RESULT_translated.mp4")