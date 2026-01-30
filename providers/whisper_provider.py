"""Whisper v3 Large speech-to-text provider using Hugging Face Transformers."""

import time
from typing import Optional

from .base import BaseTranscriptionProvider, TranscriptionResult


class WhisperProvider(BaseTranscriptionProvider):
    """
    Speech-to-text provider using OpenAI's Whisper Large v3 model.
    
    This provider uses the Hugging Face Transformers library to run
    the whisper-large-v3 model locally.
    
    Requirements:
        - transformers
        - torch
        - accelerate
    """
    
    def __init__(
        self,
        model_name: str = "openai/whisper-large-v3",
        device: str = "cuda",
        torch_dtype: str = "float16",
        language: str = "romanian"
    ):
        """
        Initialize the Whisper provider.
        
        Args:
            model_name: Hugging Face model identifier.
            device: Device to run inference on ("cuda" or "cpu").
            torch_dtype: Data type for model weights ("float16" or "float32").
            language: Language for transcription (e.g., "romanian", "english").
        """
        self._model_name = model_name
        self._device = device
        self._torch_dtype = torch_dtype
        self._language = language
        self._pipeline: Optional[object] = None
    
    @property
    def name(self) -> str:
        return "whisper_v3_large"
    
    def _load_model(self):
        """Lazy load the Whisper model and pipeline."""
        if self._pipeline is not None:
            return
        
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        
        dtype = torch.float16 if self._torch_dtype == "float16" else torch.float32
        
        # Load model
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self._model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True
        )
        model.to(self._device)
        
        # Load processor
        processor = AutoProcessor.from_pretrained(self._model_name)
        
        # Create pipeline
        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=dtype,
            device=self._device,
        )
    
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file using Whisper v3 Large.
        
        Args:
            audio_path: Path to the audio file.
            
        Returns:
            TranscriptionResult with the transcribed text.
        """
        start_time = time.time()
        
        try:
            self._load_model()
            
            result = self._pipeline(
                audio_path,
                return_timestamps=True,  # Required for audio > 30 seconds
                generate_kwargs={"language": self._language}
            )
            
            processing_time = time.time() - start_time
            
            return TranscriptionResult(
                text=result["text"].strip(),
                provider_name=self.name,
                audio_file=audio_path,
                processing_time_seconds=processing_time
            )
            
        except Exception as e:
            processing_time = time.time() - start_time
            return TranscriptionResult(
                text="",
                provider_name=self.name,
                audio_file=audio_path,
                processing_time_seconds=processing_time,
                error=str(e)
            )
