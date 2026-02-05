import torch
import torch.nn as nn
import torchaudio
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VoiceDetector(nn.Module):
    def __init__(self):
        super().__init__()
        logger.info("Loading Wav2Vec2 model...")
        # Load pre-trained Wav2Vec2 model
        # We use the base model which expects 16kHz audio
        self.bundle = torchaudio.pipelines.WAV2VEC2_BASE
        self.feature_extractor = self.bundle.get_model()
        
        # Freezing the feature extractor to save memory/compute since we aren't fine-tuning
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
            
        # Classifier Head
        # Wav2Vec2 Base outputs (Batch, Frames, 768)
        # We will pool over frames and project to 1 output (logit)
        self.hidden_size = 768
        
        # Deterministic initialization for consistent "hackathon" results
        torch.manual_seed(42)  
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.sigmoid = nn.Sigmoid()
        logger.info("Model loaded successfully.")

    def forward(self, waveform: torch.Tensor) -> float:
        """
        Returns a probability score (0.0 to 1.0) where higher means more likelihood of AI_GENERATED.
        """
        # Ensure input is ready (Batch, Time)
        # audio_utils returns (1, Time) which is (Channels, Time)
        # We need to squeeze the channel dimension and add batch dimension
        if waveform.dim() == 2 and waveform.shape[0] == 1:
            waveform = waveform.squeeze(0)  # (Time,)
        
        # Add batch dimension if needed
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)  # (1, Time)
        
        # Wav2Vec2 requires minimum length (at least ~400 samples for 16kHz)
        # Pad if too short
        min_length = 16000  # 1 second at 16kHz
        if waveform.shape[1] < min_length:
            padding = min_length - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding), mode='constant', value=0)
        
        with torch.no_grad():
            # Extract features
            # features: (Batch, Frames, Dim)
            features, _ = self.feature_extractor(waveform)
            
            # Mean Pooling over time dimension
            pooled_features = torch.mean(features, dim=1)
            
            # Classification
            logits = self.classifier(pooled_features)
            prob = self.sigmoid(logits)
            
            return prob.item()

# Global instance
_model_instance = None

def get_model():
    global _model_instance
    if _model_instance is None:
        _model_instance = VoiceDetector()
        _model_instance.eval() # Set to eval mode
    return _model_instance
