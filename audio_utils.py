import io
import base64
import requests
import torch
import numpy as np
import librosa
import soundfile as sf
import os
import uuid
from typing import Optional

TARGET_SAMPLE_RATE = 16000

def _save_to_temp_file(data: bytes, ext: str = ".mp3") -> str:
    filename = f"{uuid.uuid4()}{ext}"
    abs_path = os.path.abspath(filename)
    with open(abs_path, "wb") as f:
        f.write(data)
    return abs_path

def load_audio_from_url(url: str) -> torch.Tensor:
    """
    Downloads audio from a URL, loads it using librosa, and returns the waveform.
    """
    tmp_path = None
    try:
        response = requests.get(url, timeout=15)  # Increased timeout for reliability
        response.raise_for_status()
        
        tmp_path = _save_to_temp_file(response.content, ".mp3")
        
        # librosa.load resamples and converts to mono by default if we ask
        y, sr = librosa.load(tmp_path, sr=TARGET_SAMPLE_RATE, mono=True)
        return torch.from_numpy(y).unsqueeze(0) # (1, Time)
                
    except Exception as e:
        msg = str(e)
        if "does not exist" in msg or "pipe" in msg or "No backend" in msg:
            raise ValueError(f"Server codec error: MP3 not supported in this environment (missing ffmpeg). Please use WAV format. Original error: {e}")
        raise ValueError(f"Failed to load audio from URL: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass

def load_audio_from_base64(b64_str: str) -> torch.Tensor:
    """
    Decodes a base64 string, loads it using librosa, and returns the waveform.
    """
    tmp_path = None
    try:
        # Handle potential data URI scheme
        if "," in b64_str:
            b64_str = b64_str.split(",")[1]
            
        audio_bytes = base64.b64decode(b64_str)
        
        tmp_path = _save_to_temp_file(audio_bytes, ".mp3")
            
        y, sr = librosa.load(tmp_path, sr=TARGET_SAMPLE_RATE, mono=True)
        return torch.from_numpy(y).unsqueeze(0) # (1, Time)
                
    except Exception as e:
        msg = str(e)
        if "does not exist" in msg or "pipe" in msg or "No backend" in msg:
            raise ValueError(f"Server codec error: MP3 not supported in this environment (missing ffmpeg). Please use WAV format. Original error: {e}")
        raise ValueError(f"Failed to load audio from Base64: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass

def preprocess_audio(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """
    No longer needed as librosa does this, but kept for compatibility just in case.
    """
    # ... logic handled in load ...
    return waveform
