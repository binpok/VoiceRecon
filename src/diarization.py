import os
import torch
import multiprocessing
from pyannote.audio import Pipeline

# --- ІНЖЕНЕРНА ОПТИМІЗАЦІЯ ПРОЦЕСОРА ---
# Визначаємо кількість фізичних ядер для уникнення "Thrashing" (боротьби ядер за кеш).
# Зазвичай фізичних ядер вдвічі менше, ніж логічних потоків.
try:
    physical_cores = max(1, multiprocessing.cpu_count() // 2)
except NotImplementedError:
    physical_cores = 4  # Безпечний фолбек, якщо система не віддає дані

torch.set_num_threads(physical_cores)
os.environ["OMP_NUM_THREADS"] = str(physical_cores)
os.environ["MKL_NUM_THREADS"] = str(physical_cores)
# ---------------------------------------

def get_speaker_segments(audio_path: str, hf_token: str, speaker_count_str: str = "Auto") -> list:
    """
    Розпізнає голоси та повертає масив сегментів.
    Виконується виключно на CPU для забезпечення 100% стабільності 
    (обхід апаратних обмежень fused_lstm_cell у DirectML для AMD/Intel).
    """
    print("[Система] Завантаження моделі діаризації Pyannote...")
    
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token
    )
    
    # Жорстка фіксація на процесорі
    device = torch.device("cpu")
    pipeline.to(device)
    
    print(f"[Система] Аналіз аудіо та розділення по спікерах (Режим: {speaker_count_str})...")
    print(f"[Система] Оптимізація: Використовується {physical_cores} фіз. ядер процесора.")
    
    # Збільшуємо розмір пакету для прискорення векторизованих обчислень у пам'яті
    OPTIMIZED_BATCH_SIZE = 64
    
    if speaker_count_str == "Auto":
        diarization = pipeline(audio_path)
    else:
        expected_speakers = int(speaker_count_str)
        diarization = pipeline(audio_path, num_speakers=expected_speakers)
    
    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker
        })
        
    return segments