"""Configuration settings for the speech-to-text evaluation framework."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(Path(__file__).parent / ".env")


@dataclass
class WhisperConfig:
    """Configuration for Whisper model."""
    model_name: str = "openai/whisper-large-v3"
    device: str = "cuda"  # "cuda" or "cpu"
    torch_dtype: str = "float16"  # "float16" or "float32"
    language: str = "romanian"  # Language for transcription


@dataclass
class AzureSpeechConfig:
    """Configuration for Azure AI Speech service."""
    subscription_key: str = field(default_factory=lambda: os.environ.get("AZURE_SPEECH_KEY", ""))
    region: str = field(default_factory=lambda: os.environ.get("AZURE_SPEECH_REGION", "eastus"))
    language: str = "ro-RO"
    phrase_list: list = field(default_factory=lambda: [p.strip() for p in os.environ.get("AZURE_SPEECH_PHRASE_LIST", "").split(",") if p.strip()])
    endpoint_id: str = field(default_factory=lambda: os.environ.get("AZURE_SPEECH_ENDPOINT_ID", ""))


@dataclass
class AzureSpeechContainerConfig:
    """Configuration for Azure AI Speech container."""
    host: str = field(default_factory=lambda: os.environ.get("AZURE_SPEECH_CONTAINER_HOST", "localhost"))
    port: int = field(default_factory=lambda: int(os.environ.get("AZURE_SPEECH_CONTAINER_PORT", "5000")))
    language: str = "ro-RO"
    phrase_list: list = field(default_factory=lambda: [p.strip() for p in os.environ.get("AZURE_SPEECH_PHRASE_LIST", "").split(",") if p.strip()])
    endpoint_id: str = field(default_factory=lambda: os.environ.get("AZURE_SPEECH_ENDPOINT_ID", ""))


@dataclass
class EvaluationConfig:
    """Main evaluation configuration."""
    # Input/output paths
    audio_dir: str = "audio_samples"
    ground_truth_file: str = "ground_truth.json"
    output_dir: str = "results"
    
    # Provider configurations
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    azure_speech: AzureSpeechConfig = field(default_factory=AzureSpeechConfig)
    azure_speech_container: AzureSpeechContainerConfig = field(default_factory=AzureSpeechContainerConfig)
    
    # Evaluation settings
    providers_to_evaluate: list = field(default_factory=lambda: ["whisper", "azure_speech_realtime", "azure_speech_fast", "azure_speech_container"])


def load_config() -> EvaluationConfig:
    """Load configuration from environment and defaults."""
    return EvaluationConfig()
