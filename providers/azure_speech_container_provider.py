"""Azure AI Speech service provider using a locally deployed container."""

import time
from typing import Optional

from .base import BaseTranscriptionProvider, TranscriptionResult


class AzureSpeechContainerProvider(BaseTranscriptionProvider):
    """
    Speech-to-text provider using Azure AI Speech service running in a local container.
    
    This provider connects to a locally deployed Azure Speech container,
    useful for scenarios requiring data privacy, reduced latency, or offline operation.
    
    Requirements:
        - azure-cognitiveservices-speech
        - Azure Speech container running locally
        
    Docker command to run the container:
        docker run --rm -it -p 5000:5000 --memory 4g --cpus 4 \\
            mcr.microsoft.com/azure-cognitive-services/speechservices/speech-to-text:latest \\
            Eula=accept \\
            Billing={ENDPOINT_URI} \\
            ApiKey={API_KEY}
    """
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 5000,
        language: str = "ro-RO",
        subscription_key: Optional[str] = None
    ):
        """
        Initialize the Azure Speech container provider.
        
        Args:
            host: Hostname where the container is running (default: "localhost").
            port: Port the container is listening on (default: 5000).
            language: Language code for speech recognition (default: "ro-RO").
            subscription_key: Optional API key (required for billing, but recognition works locally).
        """
        self._host = host
        self._port = port
        self._language = language
        self._subscription_key = subscription_key or "none"
        self._endpoint = f"ws://{host}:{port}"
    
    @property
    def name(self) -> str:
        return "azure_speech_container"
    
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file using Azure AI Speech container.
        
        Args:
            audio_path: Path to the audio file.
            
        Returns:
            TranscriptionResult with the transcribed text.
        """
        import azure.cognitiveservices.speech as speechsdk
        
        start_time = time.time()
        
        try:
            # Configure the speech service to use local container
            speech_config = speechsdk.SpeechConfig(
                subscription=self._subscription_key,
                host=self._endpoint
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
