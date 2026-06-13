import os
import time
import subprocess
import requests
from pathlib import Path

def split_text_into_chunks(text: str, max_chars: int = 12000) -> list:
    """
    Розбиває гігантський діалог на смислові частини по рядках,
    щоб кожна частина гарантовано вмістилася в безпечний ліміт токенів.
    """
    lines = text.split("\n")
    chunks = []
    current_chunk = []
    current_length = 0
    
    for line in lines:
        if current_length + len(line) > max_chars and current_chunk:
            chunks.append("\n".join(current_chunk))
            current_chunk = []
            current_length = 0
        current_chunk.append(line)
        current_length += len(line)
        
    if current_chunk:
        chunks.append("\n".join(current_chunk))
    return chunks

def create_summary(dialogue_text: str, model_filename: str = "llama.gguf", language_code: str = "uk") -> str:
    project_root = Path(__file__).resolve().parent.parent
    models_dir = project_root / "models"
    data_dir = project_root / "data"
    os.makedirs(data_dir, exist_ok=True)
    
    server_exe = str(models_dir / "llama-server.exe")
    model_path = models_dir / model_filename
    
    stdout_log_path = data_dir / "llama_stdout.log"
    stderr_log_path = data_dir / "llama_stderr.log"

    if not model_path.exists():
        return f"Помилка: Файл моделі не знайдено за шляхом {model_path}"

    subprocess.run(["taskkill", "/f", "/im", "llama-server.exe"], capture_output=True)

    chunks = split_text_into_chunks(dialogue_text, max_chars=12000)
    print(f"[Система] Архітектура Map-Reduce: гігантський текст розбито на {len(chunks)} частин.")

    print("[Система] Запуск локального ШІ-сервера з безпечним контекстом 8k...")
    command = [
        server_exe,
        "-m", model_filename,
        "-c", "8192",               # Безпечний контекст (100% стабільність)
        "-ngl", "99",               # Повністю у VRAM через Vulkan
        "--port", "8080"
    ]

    stdout_file = open(stdout_log_path, "w", encoding="utf-8")
    stderr_file = open(stderr_log_path, "w", encoding="utf-8")

    server_process = subprocess.Popen(
        command,
        creationflags=subprocess.CREATE_NO_WINDOW,
        cwd=str(models_dir),
        stdout=stdout_file,
        stderr=stderr_file
    )

    url = "http://127.0.0.1:8080/v1/chat/completions"
    headers = {"Content-Type": "application/json"}

    # --- ВИПРАВЛЕНО: Жорстке очікування саме статусу 200 (повна готовність) ---
    max_retries = 40
    server_ready = False
    print("[Система] Очікування завантаження моделі у відеопам'ять VRAM (це може зайняти до хвилини)...")
    
    for attempt in range(max_retries):
        try:
            test_payload = {"model": "local", "messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}
            response = requests.post(url, json=test_payload, headers=headers, timeout=5)
            
            # Тільки 200 означає, що відеокарта повністю прийняла модель!
            if response.status_code == 200:
                server_ready = True
                print("[Система] ⚡ Модель успішно завантажена у VRAM! Сервер готовий.")
                break
            elif response.status_code == 503:
                # Порт відкритий, але йде копіювання ваг моделі у VRAM
                time.sleep(3)
            else:
                time.sleep(3)
        except requests.exceptions.RequestException:
            time.sleep(3)
            continue

    if not server_ready:
        server_process.terminate()
        stdout_file.close()
        stderr_file.close()
        return "Помилка: Не вдалося дочекатися запуску ШІ-сервера."

    try:
        if language_code == "uk":
            map_system_prompt = (
                "Ти — професійний україномовний секретар. Твоє завдання: зробити тезисний конспект тексту. "
                "НАЙГОЛОВНІШЕ ПРАВИЛО: ПИШИ ВИКЛЮЧНО УКРАЇНСЬКОЮ МОВОЮ. Будь-які англійські слова чи речення КАТЕГОРИЧНО ЗАБОРОНЕНІ."
            )
            reduce_system_prompt = (
                "Ти — головний секретар наради. Тобі надано нотатки. Склади фінальний протокол наради та список завдань. "
                "НАЙГОЛОВНІШЕ ПРАВИЛО: Весь текст, заголовки та списки ПОВИННІ бути ВИКЛЮЧНО УКРАЇНСЬКОЮ МОВОЮ. Жодного англійського слова."
            )
        else:
            map_system_prompt = "You are a business assistant. Make short bullet-point notes of this part of the conversation. Write exclusively in English."
            reduce_system_prompt = "You are a business assistant. Combine these partial notes into a final, well-structured meeting summary with Action Items. Write exclusively in English."

        # 1. ЕТАП МАР
        chunk_summaries = []
        for idx, chunk in enumerate(chunks):
            print(f"[Система] Обробка та конспектування частини {idx + 1}/{len(chunks)}...")
            
            # Додаємо нагадування прямо в повідомлення користувача
            user_msg = f"Ось частина тексту розмови:\n\n{chunk}"
            if language_code == "uk":
                user_msg += "\n\nНапиши конспект ВИКЛЮЧНО УКРАЇНСЬКОЮ МОВОЮ."

            payload = {
                "model": "local",
                "messages": [
                    {"role": "system", "content": map_system_prompt},
                    {"role": "user", "content": user_msg}
                ],
                "temperature": 0.1, # Знижено до 0.1 для максимальної передбачуваності
                "max_tokens": 1000,
                "frequency_penalty": 0.5,
                "presence_penalty": 0.3
            }
            # ... (далі код запиту без змін) ...
            
            # --- ВИПРАВЛЕНО: Додано запобіжник (Retry) на випадок перевантаження ---
            chunk_success = False
            for chunk_attempt in range(3):
                try:
                    res = requests.post(url, json=payload, headers=headers, timeout=120)
                    if res.status_code == 200:
                        chunk_text = res.json()["choices"][0]["message"]["content"].strip()
                        chunk_summaries.append(f"--- Тези частини {idx + 1} ---\n{chunk_text}")
                        chunk_success = True
                        break
                    elif res.status_code == 503:
                        print(f"[Система] Сервер зайнятий (503). Повторна спроба для частини {idx + 1}...")
                        time.sleep(5)
                    else:
                        print(f"[Система] Помилка обробки частини {idx + 1}: Код {res.status_code}")
                        break
                except requests.exceptions.RequestException:
                    print(f"[Система] Мережева помилка при обробці частини {idx + 1}. Повторна спроба...")
                    time.sleep(5)
            
            if not chunk_success:
                print(f"[Система] Пропуск частини {idx + 1} через фатальну помилку сервера.")

        if not chunk_summaries:
            return "Помилка: Не вдалося згенерувати жодного конспекту на етапі Map."

        # 2. ЕТАП REDUCE
        print("[Система] Фінальна агрегація та формування єдиного протоколу наради (Reduce)...")
        combined_notes = "\n\n".join(chunk_summaries)
        
        user_reduce_msg = f"Ось проміжні нотатки з усіх частин наради:\n\n{combined_notes}"
        if language_code == "uk":
            user_reduce_msg += "\n\nСклади фінальний протокол ВИКЛЮЧНО УКРАЇНСЬКОЮ МОВОЮ. Переклади всі англійські терміни українською!"

        reduce_payload = {
            "model": "local",
            "messages": [
                {"role": "system", "content": reduce_system_prompt},
                {"role": "user", "content": user_reduce_msg}
            ],
            "temperature": 0.2, # Знижено для суворості
            "max_tokens": 1536,
            "frequency_penalty": 0.4,
            "presence_penalty": 0.2
        }

        # Механізм повторення для фінального злиття
        for reduce_attempt in range(3):
            try:
                res = requests.post(url, json=reduce_payload, headers=headers, timeout=180)
                if res.status_code == 200:
                    final_protocol = res.json()["choices"][0]["message"]["content"].strip()
                    return f"*АВТОНОМНИЙ АНАЛІЗ МЕТОДОМ MAP-REDUCE УСПІШНО ВИКОНАНО*\n\n{final_protocol}"
                elif res.status_code == 503:
                    print("[Система] Сервер зайнятий (503). Повторна спроба Reduce...")
                    time.sleep(5)
                else:
                    return f"Помилка на етапі Reduce: Код відповіді {res.status_code}"
            except requests.exceptions.RequestException:
                time.sleep(5)

        return "Помилка на етапі Reduce: сервер не відповів після кількох спроб."

    finally:
        print("[Система] Зупинка ШІ-сервера та звільнення ресурсів...")
        server_process.terminate()
        server_process.wait()
        stdout_file.close()
        stderr_file.close()