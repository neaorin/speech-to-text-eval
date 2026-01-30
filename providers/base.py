"""Base interface for speech-to-text providers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class TranscriptionResult:
    """Result from a transcription operation."""
    text: str
    provider_name: str
    audio_file: str
    processing_time_seconds: float
    error: Optional[str] = None
    
    @property
    def success(self) -> bool:
        """Check if transcription was successful."""
        return self.error is None


class BaseTranscriptionProvider(ABC):
    """
    Abstract base class for speech-to-text providers.
    
    To create a new provider, inherit from this class and implement:
    - name property: Return the provider's unique name
    - transcribe method: Perform the actual transcription
    
    Example:
        class MyProvider(BaseTranscriptionProvider):
            @property
            def name(self) -> str:
                return "my_provider"
            
            def transcribe(self, audio_path: str) -> TranscriptionResult:
                # Your transcription logic here
                return TranscriptionResult(
                    text="transcribed text",
                    provider_name=self.name,
                    audio_file=audio_path,
                    processing_time_seconds=1.5
                )
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the unique name of this provider."""
        pass
    
    @abstractmethod
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file to text.
        
        Args:
            audio_path: Path to the audio file to transcribe.
            
        Returns:
            TranscriptionResult containing the transcribed text and metadata.
        """
        pass
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
