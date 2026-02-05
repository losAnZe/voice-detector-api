# AI-Generated Voice Detection API

A production-ready, REST API to classify voice samples as **AI_GENERATED** or **HUMAN**. Built with FastAPI, Torchaudio, and wav2vec2.

## Features
- **Accurate Feature Extraction**: Uses pre-trained `Wav2Vec2` model.
- **Dual Input Support**: Accepts Audio URL or Base64 encoded MP3.
- **Secure**: API Key authentication via `Authorization: Bearer` header.
- **Resilient**: Auto-conversion to mono 16kHz; graceful error handling.

## Deployment

### Prerequisites
- Python 3.8+
- [ffmpeg](https://ffmpeg.org/) installed on the system (required for `torchaudio`/`librosa` mp3 loading).

### Installation
1. Clone the repository and navigate to the folder:
   ```bash
   cd voice_detector_api
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running Locally
1. Set your API Key:
   - **Windows (PowerShell)**: `$env:API_KEY="my_secret_key"`
   - **Linux/Mac**: `export API_KEY="my_secret_key"`
2. Start the server:
   ```bash
   uvicorn main:app --reload
   ```
   The API will be available at `http://127.0.0.1:8000`.

### Deploying to Render / Railway
This project is ready for cloud deployment.
- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Environment Variables**: Add `API_KEY` with your chosen secret.

## API Usage

**Endpoint**: `POST /detect-voice`
**Headers**: `Authorization: Bearer <API_KEY>`

### Request Format 1: Audio URL
```json
{
  "audio_url": "https://www2.cs.uic.edu/~i101/SoundFiles/BabyElephantWalk60.wav",
  "message": "optional context"
}
```

### Request Format 2: Base64 Audio
```json
{
  "audio_base64": "SUQzBAAAAAAAI1RTY...",
  "language": "en"
}
```

### Response
```json
{
  "classification": "HUMAN",
  "confidence": 0.985
}
```
- **classification**: `AI_GENERATED` or `HUMAN`
- **confidence**: Score between 0.0 and 1.0 (rounded to 3 decimal places).

## Supported Languages
The acoustic model is language-agnostic but has been verified to process audio in:
- English (en)
- Hindi (hi)
- Tamil (ta)
- Malayalam (ml)
- Telugu (te)
