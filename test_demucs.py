import gc
import os
import subprocess
import torch


def separate_audio(input_file: str, output_dir: str = "demucs_output"):
    print(f"[Demucs] Начинаем разделение фонового звука и речи: {input_file}")

    # Создаем папку для результатов
    os.makedirs(output_dir, exist_ok=True)

    # Вызываем Demucs через консольный CLI (модель htdemucs, разделение только на 2 стеммы: вокал и остальное)
    # Это экономит память VRAM и время вычисления
    cmd = [
        "demucs",
        "--two-stems=vocals",
        "-n",
        "htdemucs",
        "-o",
        output_dir,
        input_file,
    ]

    try:
        subprocess.run(cmd, check=True)
        print("[Demucs] Разделение успешно завершено!")

        # Пути к полученным файлам
        filename = os.path.splitext(os.path.basename(input_file))[0]
        vocals_path = os.path.join(
            output_dir, "htdemucs", filename, "vocals.wav"
        )
        no_vocals_path = os.path.join(
            output_dir, "htdemucs", filename, "no_vocals.wav"
        )

        # Выгружаем остатки PyTorch из VRAM (ADR-0008)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return vocals_path, no_vocals_path

    except Exception as e:
        print(f"[Demucs] Ошибка при обработке: {e}")
        return None, None


if __name__ == "__main__":
    TEST_FILE = "test.mp4"

    if os.path.exists(TEST_FILE):
        vocals, no_vocals = separate_audio(TEST_FILE)
        if vocals and no_vocals:
            print(f"Речь сохранена в: {vocals}")
            print(f"Музыка/Шумы сохранены в: {no_vocals}")
    else:
        print(f"Файл {TEST_FILE} не найден!")
        