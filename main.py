import logging
import time
from typing import Optional
from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel, HttpUrl

from auth import verify_api_key
from audio_utils import load_audio_from_url, load_audio_from_base64
from model import get_model

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI-Generated Voice Detection API", version="1.0.0")

# --- Pydantic Models ---

class VoiceRequest(BaseModel):
    # Support both formats loosely via optional fields, 
    # but validation logic will ensure at least one is present.
    audio_url: Optional[str] = None
    message: Optional[str] = None
    audio_base64: Optional[str] = None
    language: Optional[str] = None

class DetectionResponse(BaseModel):
    classification: str
    confidence: float

# --- Events ---

@app.on_event("startup")
async def startup_event():
    logger.info("Starting up... loading model")
    get_model() # Warm up model
    logger.info("Model loaded")

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Voice Detection API is running"}

# --- Endpoints ---

@app.post("/detect-voice", response_model=DetectionResponse, dependencies=[Depends(verify_api_key)])
async def detect_voice(request: VoiceRequest):
    """
    Detects if a voice sample is AI-generated or Human.
    Accepts either 'audio_url' or 'audio_base64'.
    """
    waveform = None
    try:
        # Determine source
        if request.audio_url:
            logger.info(f"Processing URL: {request.audio_url}")
            waveform = load_audio_from_url(request.audio_url)
        elif request.audio_base64:
            logger.info("Processing Base64 input")
            waveform = load_audio_from_base64(request.audio_base64)
        else:
            raise HTTPException(status_code=400, detail="Missing audio input. Provide 'audio_url' or 'audio_base64'.")

        # Run inference
        model = get_model()
        p_ai = model(waveform)
        
        # Ensure p_ai is valid (between 0 and 1)
        p_ai = max(0.0, min(1.0, float(p_ai)))
        
        # Classification Logic
        # If p_ai >= 0.5 → classification = "AI_GENERATED"
        # Else → classification = "HUMAN"
        classification = "AI_GENERATED" if p_ai >= 0.5 else "HUMAN"
        
        # Confidence calculation
        if classification == "AI_GENERATED":
            confidence = p_ai
        else:
            confidence = 1.0 - p_ai
            
        # Ensure confidence is valid and round to 3 decimal places
        confidence = max(0.0, min(1.0, float(confidence)))
        confidence = round(confidence, 3)
        
        logger.info(f"Prediction: {classification}, Confidence: {confidence}")
        
        return DetectionResponse(
            classification=classification,
            confidence=confidence
        )

    except ValueError as ve:
        logger.error(f"Input validation error: {ve}", exc_info=True)
        # Return 400 for bad input (e.g. corrupt audio)
        raise HTTPException(status_code=400, detail=str(ve))
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Unexpected error during inference: {e}", exc_info=True)
        # Fail safe - don't expose internal details
        raise HTTPException(status_code=500, detail="Internal processing error")
