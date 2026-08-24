"""
sources/extractors/audio_extractor.py
---------------------------------------------------------------------
Audio Transcript Extractor for Noesis Source Intelligence.
---------------------------------------------------------------------
"""

import os
from typing import Dict, Any, List


def extract_audio_content(file_path: str) -> Dict[str, Any]:
    """
    Extract transcript text and timestamped segments from an audio file.
    Returns dict:
      {
        "title": str,
        "text": str,
        "segments": [{"start": float, "end": float, "text": str}],
        "extraction_method": str
      }
    """
    filename = os.path.basename(file_path) if isinstance(file_path, str) else "Audio File"
    title = f"Audio Transcript: {filename}"

    segments: List[Dict[str, Any]] = []
    full_text_lines: List[str] = []
    method_used = "audio_transcript"

    # Strategy: Try local whisper or SpeechRecognition if installed
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.AudioFile(file_path) as src:
            audio_data = r.record(src)
            text = r.recognize_google(audio_data)
            segments.append({"start": 0.0, "end": 0.0, "text": text})
            full_text_lines.append(text)
            method_used = "speech_recognition_google"
    except Exception as ex:
        # Graceful fallback description for audio files
        method_used = "audio_file_metadata_fallback"
        fallback_msg = f"[Audio file '{filename}' attached. Local ASR processing fallback: {str(ex)[:100]}]"
        full_text_lines.append(fallback_msg)

    full_text = "\n\n".join(full_text_lines)

    return {
        "title": title,
        "text": full_text,
        "segments": segments,
        "extraction_method": method_used
    }
