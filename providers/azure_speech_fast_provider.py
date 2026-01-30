"""Azure AI Speech service provider using Fast Transcription API."""

import json
import time
from pathlib import Path
from typing import Optional

from .base import BaseTranscriptionProvider, TranscriptionResult


class AzureSpeechFastProvider(BaseTranscriptionProvider):
    """
    Speech-to-text provider using Azure AI Speech Fast Transcription API.
    
    This provider uses the Fast Transcription API which is optimized for
    batch processing of audio files. It's faster than real-time for 
    pre-recorded audio and supports files up to 2 hours.
    
    Requirements:
        - requests
        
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
        Initialize the Azure Speech Fast Transcription provider.
        
        Args:
            subscription_key: Azure Speech service subscription key.
            region: Azure region (e.g., "eastus", "westus2").
            language: Language code for speech recognition (default: "en-US").
        """
        self._subscription_key = subscription_key
        self._region = region
        self._language = language
        self._endpoint = f"https://{region}.api.cognitive.microsoft.com/speechtotext/transcriptions:transcribe?api-version=2024-11-15"
    
    @property
    def name(self) -> str:
        return "azure_speech_fast"
    
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        """
        Transcribe an audio file using Azure AI Speech Fast Transcription API.
        
        Args:
            audio_path: Path to the audio file.
            
        Returns:
            TranscriptionResult with the transcribed text.
        """
        import requests
        
        start_time = time.time()
        
        try:
            # Prepare the request
            headers = {
                "Ocp-Apim-Subscription-Key": self._subscription_key,
                "Accept": "application/json",
            }
            
            # Definition for the transcription
            definition = {
                "locales": [self._language],
                "profanityFilterMode": "None",
            }
            
            # Read the audio file
            audio_file_path = Path(audio_path)
            if not audio_file_path.exists():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            
            # Prepare multipart form data
            with open(audio_path, "rb") as audio_file:
                files = {
                    "audio": (audio_file_path.name, audio_file, self._get_content_type(audio_path)),
                    "definition": (None, json.dumps(definition), "application/json"),
                }
                
                # Make the request
                response = requests.post(
                    self._endpoint,
                    headers=headers,
                    files=files,
                    timeout=300  # 5 minute timeout for large files
                )
            
            response.raise_for_status()
            result = response.json()
            
            # Extract transcribed text from phrases array
            phrases = result.get("phrases", [])
            if phrases:
                # Sort phrases by offset to ensure correct order
                sorted_phrases = sorted(phrases, key=lambda p: p.get("offsetMilliseconds", 0))
                full_text = " ".join(phrase.get("text", "") for phrase in sorted_phrases).strip()
            else:
                full_text = ""
            
            processing_time = time.time() - start_time
            
            return TranscriptionResult(
                text=full_text,
                provider_name=self.name,
                audio_file=audio_path,
                processing_time_seconds=processing_time
            )
            
        except requests.exceptions.HTTPError as e:
            processing_time = time.time() - start_time
            error_message = str(e)
            try:
                error_detail = e.response.json()
                error_message = f"{e}: {error_detail}"
            except:
                pass
            return TranscriptionResult(
                text="",
                provider_name=self.name,
                audio_file=audio_path,
                processing_time_seconds=processing_time,
                error=error_message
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
    
    def _get_content_type(self, audio_path: str) -> str:
        """Get the content type based on file extension."""
        extension = Path(audio_path).suffix.lower()
        content_types = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".m4a": "audio/mp4",
            ".webm": "audio/webm",
        }
        return content_types.get(extension, "audio/wav")
