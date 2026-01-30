"""Azure AI Speech service provider using real-time continuous recognition."""

import time
from typing import Optional

from .base import BaseTranscriptionProvider, TranscriptionResult


class AzureSpeechRealtimeProvider(BaseTranscriptionProvider):
    """
    Speech-to-text provider using Azure AI Speech service with real-time recognition.
    
    This provider uses continuous recognition which processes audio in real-time,
    suitable for streaming scenarios or when you need intermediate results.
    
    Requirements:
        - azure-cognitiveservices-speech
        
    Environment Variables:
        - AZURE_SPEECH_KEY: Your Azure Speech service subscription key
        - AZURE_SPEECH_REGION: The region of your Speech service (e.g., "eastus")
    """
    
    def __init__(
        self,
        subscription_key: str,
        region: str,
        language: str = "ro-RO"
    ):
        """
        Initialize the Azure Speech real-time provider.
        
        Args:
            subscription_key: Azure Speech service subscription key.
            region: Azure region (e.g., "eastus", "westus2").
            language: Language code for speech recognition (default: "en-US").
        """
        self._subscription_key = subscription_key
        self._region = region
        self._language = language
    
    @property
    def name(self) -> str:
        return "azure_speech_realtime"
    
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file using Azure AI Speech service with real-time recognition.
        
        Args:
            audio_path: Path to the audio file.
            
        Returns:
            TranscriptionResult with the transcribed text.
        """
        import azure.cognitiveservices.speech as speechsdk
        
        start_time = time.time()
        
        try:
            # Configure the speech service
            speech_config = speechsdk.SpeechConfig(
                subscription=self._subscription_key,
                region=self._region
            )
            speech_config.speech_recognition_language = self._language
            
            # Configure audio input from file
            audio_config = speechsdk.AudioConfig(filename=audio_path)
            
            # Create recognizer
            speech_recognizer = speechsdk.SpeechRecognizer(
                speech_config=speech_config,
                audio_config=audio_config
            )
            
            # Perform continuous recognition to handle longer audio files
            all_results = []
            done = False
            cancel_error = None
            
            def on_recognized(evt):
                if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech:
                    all_results.append(evt.result.text)
            
            def on_canceled(evt):
                nonlocal done, cancel_error
                if evt.result.reason == speechsdk.ResultReason.Canceled:
                    cancellation = speechsdk.CancellationDetails.from_result(evt.result)
                    if cancellation.reason == speechsdk.CancellationReason.Error:
                        cancel_error = f"Error: {cancellation.error_code}, {cancellation.error_details}"
                done = True
            
            def on_session_stopped(evt):
                nonlocal done
                done = True
            
            speech_recognizer.recognized.connect(on_recognized)
            speech_recognizer.canceled.connect(on_canceled)
            speech_recognizer.session_stopped.connect(on_session_stopped)
            
            # Start continuous recognition
            speech_recognizer.start_continuous_recognition()
            
            # Wait for recognition to complete
            while not done:
                time.sleep(0.1)
            
            speech_recognizer.stop_continuous_recognition()
            
            # Check for cancellation error
            if cancel_error:
                processing_time = time.time() - start_time
                return TranscriptionResult(
                    text="",
                    provider_name=self.name,
                    audio_file=audio_path,
                    processing_time_seconds=processing_time,
                    error=cancel_error
                )
            
            # Combine all recognized text
            full_text = " ".join(all_results).strip()
            
            processing_time = time.time() - start_time
            
            return TranscriptionResult(
                text=full_text,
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
