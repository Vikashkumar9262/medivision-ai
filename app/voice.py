import os
from functools import lru_cache
from io import BytesIO
from threading import Lock

_lock = Lock()

@lru_cache(maxsize=1)
def model():
    from faster_whisper import WhisperModel
    return WhisperModel(os.getenv('WHISPER_MODEL','base'), device='cpu', compute_type='int8')

def transcribe(raw, language=None):
    with _lock:
        segments, info = model().transcribe(BytesIO(raw), language=language, vad_filter=True, beam_size=3)
        parts = []
        for segment in segments:
            if segment.end > 120:
                raise ValueError('Record no more than two minutes.')
            parts.append(segment.text.strip())
        return ' '.join(parts).strip(), info.language
