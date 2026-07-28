import gc
import torch
from transformers import MarianMTModel, MarianTokenizer


def translate_segments(
    segments: list, model_name: str = "Helsinki-NLP/opus-mt-en-ru"
):
    print(f"[Translation] Загрузка модели перевода: {model_name}")

    # Загружаем токенизатор и модель с явным использованием safetensors
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name, use_safetensors=True).to(
        "cuda"
    )

    translated_segments = []

    print("[Translation] Начинаем перевод реплик...")
    for seg in segments:
        text_en = seg["text"]

        # Токенизация и перевод на GPU
        inputs = tokenizer(
            text_en, return_tensors="pt", padding=True, truncation=True
        ).to("cuda")
        translated_tokens = model.generate(**inputs)
        text_ru = tokenizer.decode(
            translated_tokens[0], skip_special_tokens=True
        )

        print(f"[{seg['start']:.2f}s -> {seg['end']:.2f}s]")
        print(f"  EN: {text_en}")
        print(f"  RU: {text_ru}\n")

        translated_segments.append(
            {
                "start": seg["start"],
                "end": seg["end"],
                "text_en": text_en,
                "text_ru": text_ru,
            }
        )

    # Выгрузка модели перевода из VRAM (ADR-0008)
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[Translation] Модель перевода выгружена из VRAM.")
    return translated_segments


if __name__ == "__main__":
    dummy_segments = [
        {
            "start": 0.0,
            "end": 2.5,
            "text": "Hello everyone, welcome to the test video.",
        },
        {
            "start": 2.6,
            "end": 5.1,
            "text": "We are building an automated video translator.",
        },
    ]

    results = translate_segments(dummy_segments)