import os
import ffmpeg

def prepare_audio(input_file_path: str, output_filename: str) -> str:
    """
    Конвертує аудіо у WAV, 1 канал, 16000 Гц.
    ЗАСТОСОВУЄ:
    1. afftdn - видалення фонового шуму (зниження на 25 децибел).
    2. loudnorm - вирівнювання гучності всіх спікерів до єдиного стандарту.
    """
    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)

    audio_filters = "afftdn=nf=-25,loudnorm"

    try:
        (
            ffmpeg
            .input(input_file_path)
            .output(output_path, ac=1, ar=16000, format='wav', af=audio_filters)
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
        return output_path
    except ffmpeg.Error as e:
        print(f"[DEBUG] Тип e.stderr: {type(e.stderr)}")
        print(f"[DEBUG] Значення e.stderr: {e.stderr}")
        if hasattr(e.stderr, 'decode'):
            err_msg = e.stderr.decode('utf-8', errors='ignore')
        else:
            err_msg = str(e.stderr)
        print("Помилка ffmpeg:", err_msg)
        raise RuntimeError(f"FFmpeg Error: {err_msg}")