"""Speech-to-text providers package."""

from .base import BaseTranscriptionProvider
from .whisper_provider import WhisperProvider
from .azure_speech_realtime_provider import AzureSpeechRealtimeProvider
from .azure_speech_fast_provider import AzureSpeechFastProvider
from .azure_speech_container_provider import AzureSpeechContainerProvider

# Backward compatibility alias
AzureSpeechProvider = AzureSpeechRealtimeProvider

__all__ = [
    "BaseTranscriptionProvider",
    "WhisperProvider", 
    "AzureSpeechProvider",
    "AzureSpeechRealtimeProvider",
    "AzureSpeechFastProvider",
    "AzureSpeechContainerProvider",
]
