import os
import sys
from pathlib import Path

if getattr(sys, 'frozen', False):
    PROJECT_ROOT = Path(sys.executable).parent
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

whisper_dll_path = PROJECT_ROOT / "models" / "whisper_dlls"

if whisper_dll_path.exists():
    os.add_dll_directory(str(whisper_dll_path))
else:
    print(f"[Попередження] Папку з DLL не знайдено за шляхом: {whisper_dll_path}")

from pywhispercpp.model import Model

def transcribe_with_words(audio_path: str) -> list:
    """
    Транскрибує аудіо та повертає масив слів із їхніми часовими мітками.
    Працює в режимі максимальної достовірності до оригінального джерела звуку.
    """
    # Вказуємо абсолютний шлях до файлу моделі поруч з exe
    model_path = str(PROJECT_ROOT / "models" / "ggml-large-v3-turbo.bin")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Файл моделі не знайдено: {model_path}")
        
    model = Model(model_path)

    segments = model.transcribe(
        audio_path, 
        print_realtime=False, 
        print_progress=False, 
        language="uk"
    )
    
    words_data = []
    
    for segment in segments:
        start_s = segment.t0 / 100.0
        end_s = segment.t1 / 100.0
        
        text = segment.text.strip()
        if not text:
            continue
            
        words = text.split()
        if not words:
            continue
            
        duration_per_word = (end_s - start_s) / len(words)
        
        for i, word in enumerate(words):
            w_start = start_s + (i * duration_per_word)
            w_end = w_start + duration_per_word
            words_data.append({
                "word": word,
                "start": w_start,
                "end": w_end
            })
            
    return words_data