import os
import sys
from time import perf_counter

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import errors

# Загружаем GEMINI_API_KEY из файла .env в переменные окружения
load_dotenv()


def ask_gemini(prompt: str) -> str:
    """Отправляет запрос в облачную модель Gemini Helium через Interactions API."""
    try:
       client = genai.Client()  # Автоматически читает GEMINI_API_KEY из окружения
       generation_config = {
        "max_output_tokens": 65536,
        "thinking_level": "low",
       }

       interaction = client.interactions.create(
          model="gemini-helium",
          input=prompt,
          generation_config=generation_config,
       )
       return interaction.output_text
    
    except errors.APIError as e:
        print(f"Ошибка Gemini API (код {e.code}): {e.message}")
    except Exception as e:  # noqa: BLE001
        print(f"Сбой подключения: {e}")


def ask_ollama(prompt: str, model: str = "llama3.2:3b") -> str:
    """Отправляет запрос в локальную модель Ollama по HTTP."""
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["response"]

    except requests.exceptions.ConnectionError:
        return "Ошибка: не удалось подключиться к Ollama. Проверьте, запущен ли сервис."
    except requests.exceptions.Timeout:
        return "Ошибка: превышено время ожидания ответа от Ollama (60 сек)."
    except requests.exceptions.HTTPError as e:
        return f"Ошибка HTTP от Ollama (возможно, не скачана модель {model}): {e}"
    except Exception as e:  # noqa: BLE001
        return f"Непредвиденная ошибка при запросе к Ollama: {e}"


def response_time(func) -> None:
    start = perf_counter()
    result = func()
    end = perf_counter()
    print(f"Время ответа: {end - start:.2f} сек")
    return result


def main() -> None:
    default_prompt = "Объясни в 2 предложениях, чем комар отличается от слона"

    # Проверяем, передан ли хотя бы один аргумент помимо имени скрипта
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])  # First argument
    else:
        prompt = default_prompt  # No argument provided

    print("=== 1. Облако: Gemini API (gemini-helium) ===")
    if not os.getenv("GEMINI_API_KEY"):
        print("Ошибка: не найден GEMINI_API_KEY в файле .env")
    else:
        print(response_time(lambda: ask_gemini(prompt)))

    print("\n=== 2. Локально: Ollama (llama3.2:3b) ===")
    print(response_time(lambda: ask_ollama(prompt)))


if __name__ == "__main__":
    main()
