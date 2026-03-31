"""Azure AI Speech service provider using real-time continuous recognition."""

import os
import time
from typing import List, Optional

from .base import BaseTranscriptionProvider, TranscriptionResult

import azure.cognitiveservices.speech as speechsdk


class _BinaryFileReaderCallback(speechsdk.audio.PullAudioInputStreamCallback):
    """Callback to read binary audio data from a file for compressed audio input."""

    def __init__(self, filename: str):
        super().__init__()
        self._file_h = open(filename, "rb")

    def read(self, buffer: memoryview) -> int:
        try:
            size = buffer.nbytes
            frames = self._file_h.read(size)
            buffer[:len(frames)] = frames
            return len(frames)
        except Exception as ex:
            print(f"Exception in `read`: {ex}")
            raise

    def close(self) -> None:
        try:
            self._file_h.close()
        except Exception as ex:
            print(f"Exception in `close`: {ex}")
            raise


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
        language: str = "ro-RO",
        phrase_list: Optional[List[str]] = None,
        endpoint_id: Optional[str] = None
    ):
        """
        Initialize the Azure Speech real-time provider.
        
        Args:
            subscription_key: Azure Speech service subscription key.
            region: Azure region (e.g., "eastus", "westus2").
            language: Language code for speech recognition (default: "en-US").
            phrase_list: Optional list of phrases to boost recognition accuracy.
            endpoint_id: Optional custom model endpoint ID for Custom Speech.
        """
        self._subscription_key = subscription_key
        self._region = region
        self._language = language
        self._phrase_list = phrase_list or []
        self._endpoint_id = endpoint_id
    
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
        start_time = time.time()
        
        try:
            # Configure the speech service
            speech_config = speechsdk.SpeechConfig(
                subscription=self._subscription_key,
                region=self._region
            )

            # Set the recognition language and optional custom model endpoint
            source_language_config = speechsdk.languageconfig.SourceLanguageConfig(self._language, self._endpoint_id)
            
            # Configure audio input from file (support compressed formats like MP3)
            audio_config = self._create_audio_config(speechsdk, audio_path)
            
            # Create recognizer
            speech_recognizer = speechsdk.SpeechRecognizer(
                speech_config=speech_config,
                source_language_config=source_language_config,
                audio_config=audio_config
            )
            
            # Add phrase list to boost recognition accuracy
            if self._phrase_list:
                phrase_list_grammar = speechsdk.PhraseListGrammar.from_recognizer(speech_recognizer)
                for phrase in self._phrase_list:
                    phrase_list_grammar.addPhrase(phrase)
            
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

    @staticmethod
    def _create_audio_config(speechsdk, audio_path: str):
        """Create an AudioConfig, using compressed stream for non-WAV files."""
        ext = os.path.splitext(audio_path)[1].lower()
        format_map = {
            ".mp3": speechsdk.AudioStreamContainerFormat.MP3,
            ".ogg": speechsdk.AudioStreamContainerFormat.OGG_OPUS,
            ".opus": speechsdk.AudioStreamContainerFormat.OGG_OPUS,
            ".flac": speechsdk.AudioStreamContainerFormat.FLAC,
        }
        if ext in format_map:
            compressed_format = speechsdk.audio.AudioStreamFormat(
                compressed_stream_format=format_map[ext]
            )
            callback = _BinaryFileReaderCallback(audio_path)
            stream = speechsdk.audio.PullAudioInputStream(
                stream_format=compressed_format,
                pull_stream_callback=callback
            )
            return speechsdk.audio.AudioConfig(stream=stream)
        return speechsdk.AudioConfig(filename=audio_path)
