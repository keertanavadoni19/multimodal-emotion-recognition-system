"""
utils/speech_to_text.py
=========================
Speech-to-Text module.

Uses the `SpeechRecognition` library's Google Web Speech API recognizer
(`recognize_google`) — a free, no-API-key-required endpoint that works
well for short demo recordings, with the important caveat that it
requires internet access at inference time.

Used by:
  - routes/speech_routes.py (Speech Emotion Recognition + Speech-to-Text page)

If you don't have reliable internet at your demo venue, tell me and I'll
swap this implementation for an offline pretrained Whisper model
(openai/whisper-base via transformers) with the exact same function
signature, so nothing else in the app needs to change.
"""

import logging

import speech_recognition as sr

logger = logging.getLogger(__name__)

_recognizer = sr.Recognizer()
# recognize_google() has NO network timeout by default, so an unreachable or
# slow endpoint could hang the request indefinitely. Fail after 15 s instead.
_recognizer.operation_timeout = 15

# NOTE: energy thresholds only affect Recognizer.listen() (live microphone).
# Files are read in full with Recognizer.record(), so they are not needed.


def transcribe_audio(wav_path: str) -> dict:
    """
    Transcribe a WAV file (16kHz mono, as produced by
    speech_routes.convert_to_wav) into text using Google's free Web
    Speech API.

    Returns:
        {
            "text": str,
            "success": bool,
            "error": str or None
        }
    """
    try:
        with sr.AudioFile(wav_path) as source:
            # BUG FIX: adjust_for_ambient_noise(source, duration=0.5) used to
            # be called here. On an AudioFile it CONSUMES the first 0.5 s of
            # the recording, so the first word(s) were never transcribed.
            # The whole file is now recorded from the very first sample.
            audio_data = _recognizer.record(source)
        if not audio_data.frame_data:
            return {"text": "", "success": False, "error": "Audio file is empty."}
    except Exception as e:
        logger.exception("Failed to load audio file for transcription")
        return {"text": "", "success": False, "error": f"Audio loading failed: {e}"}

    try:
        text = _recognizer.recognize_google(audio_data, language="en-US")
        return {"text": text, "success": True, "error": None}

    except sr.UnknownValueError:
        # Audio was understood as speech-shaped but no words could be
        # confidently transcribed (e.g. too quiet, too short, mumbled)
        logger.warning("Speech-to-text: could not understand audio")
        return {
            "text": "",
            "success": False,
            "error": "Could not understand the audio. Please speak clearly and try again.",
        }

    except sr.RequestError as e:
        # Network/API failure — the Google Web Speech endpoint requires
        # internet access, so this fires if offline or the API is down
        logger.error("Speech-to-text API request failed: %s", e)
        return {
            "text": "",
            "success": False,
            "error": f"Speech recognition service unavailable (check internet connection): {e}",
        }

    except Exception as e:
        logger.exception("Unexpected speech-to-text error")
        return {"text": "", "success": False, "error": str(e)}
