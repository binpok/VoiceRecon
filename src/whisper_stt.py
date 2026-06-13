import os

# Додаємо шлях до DLL перед імпортом pywhispercpp
os.add_dll_directory(r"D:\pywhispercpp\build\temp.win-amd64-cpython-311\Release\_pywhispercpp\bin")

from pywhispercpp.model import Model

def transcribe_with_words(audio_path: str) -> list:
    """
    Транскрибує аудіо та повертає масив слів із їхніми часовими мітками.
    Працює в режимі максимальної достовірності до оригінального джерела звуку.
    """
    model = Model('large-v3-turbo')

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