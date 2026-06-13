import re
import json
import os
import sys
from pathlib import Path

# 1. РОЗУМНИЙ ПОШУК КОРЕНЕВОЇ ПАПКИ (Підготовка до .exe)
if getattr(sys, 'frozen', False):
    # Якщо програма запущена як скомпільований .exe файл
    BASE_DIR = Path(sys.executable).parent
else:
    # Якщо програма запущена як звичайний Python-скрипт
    BASE_DIR = Path(__file__).resolve().parent.parent

DICT_PATH = BASE_DIR / "surzhyk_dict.json"

# 2. БАЗОВИЙ СЛОВНИК (Використовується для створення шаблону)
# Зверни увагу: у JSON слеші для меж слова (\b) мають бути подвійними (\\b)
DEFAULT_DICT = {
    "\\bда\\b": "так",
    "\\bнє\\b": "ні",
    "\\bпоняв\\b": "зрозумів",
    "\\bпоняла\\b": "зрозуміла",
    "\\bканєшно\\b": "звісно",
    "\\bтіпа\\b": "ніби",
    "\\bкарочє\\b": "коротше",
    "\\bвспіваю\\b": "встигаю",
    "\\bпорішає\\b": "вирішить",
    "\\bсьодня\\b": "сьогодні",
    "\\bщас\\b": "зараз",
    "\\bполучається\\b": "виходить",
    "\\bсамий кращий\\b": "найкращий",
    "\\bок\\b": "добре",
    "\\bокей\\b": "добре"
}

def load_dictionary() -> dict:
    """Завантажує словник з JSON або створює базовий, якщо його немає."""
    if not DICT_PATH.exists():
        # Створюємо файл із базовими значеннями поруч з програмою
        with open(DICT_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_DICT, f, ensure_ascii=False, indent=4)
        return DEFAULT_DICT
    
    try:
        with open(DICT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[Система] Не вдалося прочитати словник {DICT_PATH}: {e}. Використовується базовий.")
        return DEFAULT_DICT

# Завантажуємо словник у пам'ять під час старту програми
SURZHYK_DICT = load_dictionary()

def clean_surzhyk(text: str) -> str:
    """Проганяє текст через словник замін."""
    cleaned_text = text
    for pattern, replacement in SURZHYK_DICT.items():
        cleaned_text = re.sub(pattern, replacement, cleaned_text, flags=re.IGNORECASE)
    return cleaned_text

def get_overlap(start1: float, end1: float, start2: float, end2: float) -> float:
    return max(0.0, min(end1, end2) - max(start1, start2))

def format_time(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

def align_words_with_speakers(words_data: list, speaker_segments: list) -> str:
    aligned_dialogue = []
    
    for w in words_data:
        max_overlap = 0.0
        assigned_speaker = None
        w_start = w['start']
        w_end = w['end']
        w_mid = (w_start + w_end) / 2.0
        
        for d in speaker_segments:
            overlap = get_overlap(w_start, w_end, d['start'], d['end'])
            if overlap > max_overlap:
                max_overlap = overlap
                assigned_speaker = d['speaker']
        
        if max_overlap == 0.0 and speaker_segments:
            closest_speaker = None
            min_distance = float('inf')
            for d in speaker_segments:
                d_mid = (d['start'] + d['end']) / 2.0
                dist = abs(w_mid - d_mid)
                if dist < min_distance:
                    min_distance = dist
                    closest_speaker = d['speaker']
            if min_distance < 2.0:
                assigned_speaker = closest_speaker
                
        if not assigned_speaker:
            assigned_speaker = "Unknown"
        
        if aligned_dialogue and aligned_dialogue[-1]['speaker'] == assigned_speaker:
            aligned_dialogue[-1]['text'] += f" {w['word']}"
            aligned_dialogue[-1]['end'] = w_end 
        else:
            aligned_dialogue.append({
                "speaker": assigned_speaker, 
                "text": w['word'],
                "start": w_start,
                "end": w_end
            })
            
    result_lines = []
    for line in aligned_dialogue:
        t_start = format_time(line['start'])
        t_end = format_time(line['end'])
        
        # Застосовуємо словник до готового речення
        normalized_text = clean_surzhyk(line['text'])
        
        result_lines.append(f"[{t_start} - {t_end}] [{line['speaker']}]: {normalized_text}")
        
    return "\n".join(result_lines)