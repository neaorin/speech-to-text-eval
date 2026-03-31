# Speech-to-Text Evaluation Framework

A modular Python framework for evaluating speech-to-text models using the jiwer library.

## Features

- **Pluggable Provider Architecture**: Easily add new speech-to-text providers
- **Comprehensive Metrics**: Evaluates all jiwer metrics:
  - **WER** (Word Error Rate)
  - **MER** (Match Error Rate)
  - **WIL** (Word Information Lost)
  - **WIP** (Word Information Preserved)
  - **CER** (Character Error Rate)
- **Multiple Output Formats**: JSON files and console tables
- **Built-in Providers**:
  - OpenAI Whisper v3 Large (via Hugging Face Transformers)
  - Azure AI Speech Service (Real-time recognition)
  - Azure AI Speech Service (Fast Transcription API)
  - Azure AI Speech Container (Local/on-premise deployment)

## Project Structure

```
speech-to-text-eval/
├── config.py                              # Configuration settings
├── evaluator.py                           # jiwer evaluation metrics
├── run_evaluation.py                      # Main evaluation runner
├── requirements.txt                       # Python dependencies
├── ground_truth.json                      # Sample ground truth file
├── providers/
│   ├── __init__.py
│   ├── base.py                            # Base provider interface
│   ├── whisper_provider.py                # Whisper v3 Large provider
│   ├── azure_speech_realtime_provider.py  # Azure Speech real-time provider
│   ├── azure_speech_fast_provider.py      # Azure Speech Fast Transcription API
│   └── azure_speech_container_provider.py # Azure Speech container provider
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

### GStreamer (required for compressed audio formats)

If you plan to use compressed audio files (MP3, OGG, OPUS, FLAC) with the Azure Speech SDK providers, you must install GStreamer:

**Windows:**

1. Download the installer from [gstreamer.freedesktop.org](https://gstreamer.freedesktop.org/download/)
2. Install to `C:\gstreamer` (run in PowerShell as admin):
   ```powershell
   msiexec /passive INSTALLLEVEL=1000 INSTALLDIR=C:\gstreamer /i <installer>.msi
   ```
3. Set environment variables:
   - `GST_PLUGIN_PATH` = `C:\gstreamer\1.0\msvc_x86_64\lib\gstreamer-1.0`
   - `GSTREAMER_ROOT_X86_64` = `C:\gstreamer\1.0\msvc_x86_64`
4. Add `C:\gstreamer\1.0\msvc_x86_64\bin` to your system `PATH`
5. Reboot

**Linux (Debian/Ubuntu):**

```bash
sudo apt-get install libgstreamer1.0-0 gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly
```

> **Note:** WAV/PCM files work without GStreamer. GStreamer is only needed for compressed formats.

## Configuration

### Environment Variables

Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

#### Azure Speech Service (Cloud)
```bash
export AZURE_SPEECH_KEY="your-subscription-key"
export AZURE_SPEECH_REGION="eastus"
```

#### Azure Speech Container (Local)
```bash
export AZURE_SPEECH_CONTAINER_HOST="localhost"
export AZURE_SPEECH_CONTAINER_PORT="5000"
```

## Providers

### 1. Whisper v3 Large (`whisper`)

OpenAI's Whisper Large v3 model running locally via Hugging Face Transformers.

**Requirements:**
- `transformers`
- `torch`
- `accelerate`
- CUDA-capable GPU recommended

**Configuration:**
```python
WhisperConfig(
    model_name="openai/whisper-large-v3",
    device="cuda",          # "cuda" or "cpu"
    torch_dtype="float16",  # "float16" or "float32"
    language="romanian"
)
```

### 2. Azure Speech Real-time (`azure_speech_realtime`)

Azure AI Speech service using continuous real-time recognition. Processes audio in real-time, suitable for streaming scenarios.

**Requirements:**
- `azure-cognitiveservices-speech`
- Azure Speech service subscription

**Environment Variables:**
- `AZURE_SPEECH_KEY`: Your Azure Speech subscription key
- `AZURE_SPEECH_REGION`: The region of your Speech service (e.g., "eastus")

### 3. Azure Speech Fast Transcription (`azure_speech_fast`)

Azure AI Speech Fast Transcription API optimized for batch processing. Faster than real-time for pre-recorded audio, supports files up to 2 hours.

**Requirements:**
- `requests`
- Azure Speech service subscription

**Environment Variables:**
- `AZURE_SPEECH_KEY`: Your Azure Speech subscription key
- `AZURE_SPEECH_REGION`: The region of your Speech service (e.g., "eastus")

### 4. Azure Speech Container (`azure_speech_container`)

Azure AI Speech running in a local Docker container. Ideal for data privacy, reduced latency, or offline operation.

**Requirements:**
- `azure-cognitiveservices-speech`
- Docker with Azure Speech container running

**Environment Variables:**
- `AZURE_SPEECH_CONTAINER_HOST`: Container hostname (default: "localhost")
- `AZURE_SPEECH_CONTAINER_PORT`: Container port (default: "5000")

**Docker Command:**
```bash
docker run --rm -it -p 5000:5000 --memory 4g --cpus 4 \
    mcr.microsoft.com/azure-cognitive-services/speechservices/speech-to-text:latest \
    Eula=accept \
    Billing={ENDPOINT_URI} \
    ApiKey={API_KEY}
```

### Ground Truth Format

Create a `ground_truth.json` file mapping audio filenames to reference transcriptions:

```json
{
    "audio1.wav": "reference transcription for audio one",
    "audio2.wav": "reference transcription for audio two"
}
```

## Usage

### Basic Usage

```bash
python run_evaluation.py --audio-dir ./audio_samples --ground-truth ./ground_truth.json
```

### Command Line Options

```bash
python run_evaluation.py \
    --audio-dir ./audio_samples \
    --ground-truth ./ground_truth.json \
    --output-dir ./results \
    --providers whisper azure_speech_realtime azure_speech_fast azure_speech_container \
    --device cuda
```

**Available Provider Names:**
- `whisper` - Whisper v3 Large
- `azure_speech_realtime` - Azure Speech real-time recognition
- `azure_speech_fast` - Azure Speech Fast Transcription API
- `azure_speech_container` - Azure Speech local container

### Programmatic Usage

```python
from run_evaluation import EvaluationRunner, print_results_table
from config import EvaluationConfig

# Create configuration
config = EvaluationConfig()
config.audio_dir = "my_audio_files"
config.ground_truth_file = "my_ground_truth.json"

# Run evaluation
runner = EvaluationRunner(config)
runner.setup_default_providers()
report = runner.run_evaluation()

# Display results
print_results_table(report)

# Save to JSON
runner.save_report(report, "my_report.json")
```

## Adding Custom Providers

Create a new provider by inheriting from `BaseTranscriptionProvider`:

```python
from providers.base import BaseTranscriptionProvider, TranscriptionResult
import time

class MyCustomProvider(BaseTranscriptionProvider):
    
    @property
    def name(self) -> str:
        return "my_custom_provider"
    
    def transcribe(self, audio_path: str) -> TranscriptionResult:
        start_time = time.time()
        
        # Your transcription logic here
        transcribed_text = my_transcription_api(audio_path)
        
        return TranscriptionResult(
            text=transcribed_text,
            provider_name=self.name,
            audio_file=audio_path,
            processing_time_seconds=time.time() - start_time
        )
```

Then register it with the runner:

```python
runner = EvaluationRunner(config)
runner.register_provider(MyCustomProvider())
```

## Output Example

### Console Table Output

```
====================================================================================================
EVALUATION RESULTS SUMMARY
====================================================================================================
        Provider         |    WER     |    MER     |    WIL     |    WIP     |    CER     |  Samples   |  Time (s)  
--------------------------------------------------------------------------------------------------------------------
    whisper_v3_large     |   5.23%    |   4.89%    |   9.12%    |  90.88%    |   2.15%    |     10     |   45.2     
  azure_speech_realtime  |   7.45%    |   6.92%    |  12.34%    |  87.66%    |   3.21%    |     10     |   32.1     
    azure_speech_fast    |   6.89%    |   6.45%    |  11.23%    |  88.77%    |   2.98%    |     10     |   12.5     
 azure_speech_container  |   7.12%    |   6.78%    |  11.89%    |  88.11%    |   3.05%    |     10     |   28.3     
====================================================================================================
```

### JSON Output

```json
{
  "timestamp": "2026-01-30T10:30:00",
  "providers": {
    "whisper_v3_large": {
      "aggregate_metrics": {
        "wer": 0.0523,
        "mer": 0.0489,
        "wil": 0.0912,
        "wip": 0.9088,
        "cer": 0.0215
      },
      "samples": [...]
    }
  }
}
```

## Metrics Explained

| Metric | Description | Range | Ideal |
|--------|-------------|-------|-------|
| **WER** | Word Error Rate - (Substitutions + Deletions + Insertions) / Reference Words | 0-∞ | 0 |
| **MER** | Match Error Rate - Errors / (Errors + Correct Matches) | 0-1 | 0 |
| **WIL** | Word Information Lost - Amount of word information lost | 0-1 | 0 |
| **WIP** | Word Information Preserved - Amount of word information preserved | 0-1 | 1 |
| **CER** | Character Error Rate - Character-level WER | 0-∞ | 0 |

## License

MIT
