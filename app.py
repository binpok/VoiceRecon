import os
import sys
import time
import re
from pathlib import Path

# 1. Визначаємо корінь проєкту та додаємо його в систему імпортів Python
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

# 2. Глобальний фікс ffmpeg для Windows
FFMPEG_DIR = str(PROJECT_ROOT / "models")
if FFMPEG_DIR not in os.environd["PATH"]:
    os.environ["PATH"] = FFMPEG_DIR + os.pathsep + os.environ["PATH"]

# 3. Імпортуємо сторонні бібліотеки
import streamlit as st
from pydub import AudioSegment
import torchaudio

AudioSegment.converter = str(PROJECT_ROOT / "models" / "ffmpeg.exe")

# 4. Імпортуємо локальні модулі
from src.audio_prep import prepare_audio
from src.diarization import get_speaker_segments
from src.whisper_stt import transcribe_with_words
from src.llm_summary import create_summary
from src.alignment import align_words_with_speakers  

# 5. Глобальні конфігурації
LLM_MODEL_NAME = "llama.gguf"
TOKEN_FILE = os.path.join(PROJECT_ROOT, "hf_token.txt")

def get_saved_token():
    """Зчитує збережений токен із локального файлу."""
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, "r") as f:
            return f.read().strip()
    return ""

# --- НАЛАШТУВАННЯ СТОРІНКИ ТА CSS ---
st.set_page_config(page_title="VoiceRecon | Аналіз нарад", layout="wide")

# ВИПРАВЛЕНО: Повернули header та MainMenu, залишили лише приховування непотрібного футера
custom_css = """
<style>
    footer {visibility: hidden;}

    /* Головні заголовки */
    .main-title {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 2.5rem;
        font-weight: 600;
        color: #1E88E5; /* Синій акцент */
        margin-bottom: 0.2rem;
        padding-top: 1rem;
    }
    .sub-title {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        font-size: 1.1rem;
        color: #6c757d;
        margin-bottom: 2rem;
        border-bottom: 1px solid #e0e0e0;
        padding-bottom: 1rem;
    }
    
    /* Стилізація вкладок (Tabs) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1.1rem;
        font-weight: 500;
        padding-top: 15px;
        padding-bottom: 15px;
    }
    
    /* Відступи для блоку файлів */
    .file-uploader-box {
        margin-top: 1rem;
        margin-bottom: 2rem;
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Ініціалізація змінних сесії
if "uploaded_file_path" not in st.session_state:
    st.session_state.uploaded_file_path = None
if "final_dialogue" not in st.session_state:
    st.session_state.final_dialogue = None
if "final_summary" not in st.session_state:
    st.session_state.final_summary = None
if "elapsed_time_str" not in st.session_state:
    st.session_state.elapsed_time_str = None

# --- БІЧНА ПАНЕЛЬ (SIDEBAR) ---
with st.sidebar:
    st.markdown("### VoiceRecon Panel")
    st.markdown("Параметри системи та авторизація")
    st.divider()
    
    st.markdown("#### Доступ до Pyannote")
    hf_token_input = st.text_input("Введіть Hugging Face Token", value=get_saved_token(), type="password")
    if st.button("Зберегти токен", use_container_width=True):
        if hf_token_input:
            with open(TOKEN_FILE, "w") as f:
                f.write(hf_token_input.strip())
            st.success("Токен успішно збережено.")
        else:
            st.warning("Токен не може бути порожнім.")

    HF_TOKEN = hf_token_input
    
    st.divider()
    
    st.markdown("#### Налаштування аналізу")
    language_choice = st.radio(
        "Мова формування протоколу:", 
        ["Українська", "English"]
    )
    
    speaker_count = st.selectbox(
        "Кількість співрозмовників:",
        options=["Auto", "1", "2", "3", "4", "5", "6"],
        help="Вкажіть точну кількість людей на записі для кращої точності розпізнавання. Якщо не впевнені — залиште Auto."
    )

# --- ГОЛОВНИЙ ЕКРАН ---
st.markdown("<div class='main-title'>VoiceRecon</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Локальна система транскрибації та семантичного аналізу нарад</div>", unsafe_allow_html=True)

st.markdown("<div class='file-uploader-box'>", unsafe_allow_html=True)
uploaded_file = st.file_uploader("Завантажте аудіо або відео файл (mp3, mp4, wav, m4a)", label_visibility="collapsed")
st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is not None:
    temp_input_path = os.path.join("data", uploaded_file.name)
    os.makedirs("data", exist_ok=True)
    with open(temp_input_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.session_state.uploaded_file_path = temp_input_path

# Кнопка запуску процесу
if st.button("Почати обробку", type="primary", use_container_width=True):
    if not HF_TOKEN:
        st.error("Будь ласка, введіть та збережіть Hugging Face Token у бічній панелі зліва.")
    elif not st.session_state.uploaded_file_path:
        st.warning("Спочатку завантажте файл.")
    else:
        with st.status("Виконання аналізу...", expanded=True) as status:
            try:
                start_time = time.time()
                progress_bar = st.progress(0, text="Ініціалізація процесу...")

                # Крок 1: Підготовка
                progress_bar.progress(10, text="1. Підготовка аудіо (WAV, 16kHz, Mono)...")
                st.write("Підготовка аудіо-файлу...")
                clean_audio_path = prepare_audio(st.session_state.uploaded_file_path, "clean_audio.wav")
                
                # Крок 2: Текст
                progress_bar.progress(30, text="2. Транскрибація тексту (Whisper Vulkan)...")
                st.write("Транскрибація тексту...")
                words_data = transcribe_with_words(clean_audio_path)
                
                # Крок 3: Голоси
                progress_bar.progress(60, text=f"3. Діаризація спікерів (Pyannote)...")
                st.write("Розпізнавання голосів...")
                speaker_segments = get_speaker_segments(clean_audio_path, HF_TOKEN, speaker_count)
                st.write("Діаризація успішно завершена на процесорі.")
                
                # Крок 4: Злиття
                progress_bar.progress(85, text="4. Синхронізація тексту та голосів...")
                st.write("Синхронізація тексту та голосів...")
                dialogue = align_words_with_speakers(words_data, speaker_segments)
                st.session_state.final_dialogue = dialogue
                
                # Крок 5: Аналіз
                progress_bar.progress(95, text="5. Генерація протоколу (LLaMA Map-Reduce)...")
                st.write("Генерація підсумкового протоколу...")
                lang_code = "uk" if language_choice == "Українська" else "en"
                summary = create_summary(dialogue, LLM_MODEL_NAME, lang_code)
                st.session_state.final_summary = summary
                
                progress_bar.progress(100, text="Завершено")
                end_time = time.time()
                
                elapsed_time = int(end_time - start_time)
                minutes, seconds = divmod(elapsed_time, 60)
                st.session_state.elapsed_time_str = f"{minutes:02d}:{seconds:02d}"
                
                status.update(label="Аналіз успішно завершено", state="complete", expanded=False)
                st.toast("Цикл обробки виконано успішно.")
                
            except Exception as e:
                if 'progress_bar' in locals():
                    progress_bar.empty()
                status.update(label="Виникла критична помилка", state="error", expanded=True)
                st.error(f"Деталі помилки: {str(e)}")

# Виведення часу виконання
if st.session_state.elapsed_time_str:
    st.success(f"Загальний час обробки: {st.session_state.elapsed_time_str}")

# --- БЛОК РЕЗУЛЬТАТІВ ---
if st.session_state.final_summary and st.session_state.final_dialogue:
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Ідентифікація спікерів (схована в Expander)
    with st.expander("Редагування імен співрозмовників", expanded=False):
        st.info("Вкажіть реальні імена учасників. Після збереження діалог оновиться, а протокол буде автоматично переписано.")
        unique_speakers = list(set(re.findall(r'\[([a-zA-Zа-яА-ЯіІїЇєЄґҐ_]+(?:_[0-9]+)?)\]:', st.session_state.final_dialogue)))
        unique_speakers.sort()
        
        with st.form("rename_form"):
            cols = st.columns(4)
            new_names = {}
            for i, spk in enumerate(unique_speakers):
                with cols[i % 4]:
                    new_names[spk] = st.text_input(f"{spk}:", value=spk)
                    
            submit_names = st.form_submit_button("Застосувати зміни та оновити протокол")
            
            if submit_names:
                updated_dialogue = st.session_state.final_dialogue
                for old_name, new_name in new_names.items():
                    if old_name != new_name:
                        updated_dialogue = updated_dialogue.replace(f"[{old_name}]:", f"[{new_name}]:")
                
                st.session_state.final_dialogue = updated_dialogue
                
                with st.spinner("Переписування протоколу наради..."):
                    lang_code = "uk" if language_choice == "Українська" else "en"
                    new_summary = create_summary(st.session_state.final_dialogue, LLM_MODEL_NAME, lang_code)
                    st.session_state.final_summary = new_summary
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Вкладки з результатами
    tab1, tab2 = st.tabs(["Структурований протокол", "Повна транскрипція діалогу"])
    
    with tab1:
        st.write(st.session_state.final_summary)
        
    with tab2:
        st.text_area("Текст", value=st.session_state.final_dialogue, height=700, label_visibility="collapsed")