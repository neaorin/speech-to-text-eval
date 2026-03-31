"""Main evaluation runner for speech-to-text models."""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from config import EvaluationConfig, load_config
from evaluator import JiwerEvaluator, EvaluationMetrics
from providers import (
    BaseTranscriptionProvider,
    WhisperProvider,
    AzureSpeechRealtimeProvider,
    AzureSpeechFastProvider,
    AzureSpeechContainerProvider,
)


@dataclass
class SampleResult:
    """Result for a single audio sample evaluation."""
    audio_file: str
    reference_text: str
    hypothesis_text: str
    metrics: Dict
    processing_time_seconds: float
    error: Optional[str] = None


@dataclass
class ProviderResult:
    """Aggregated results for a provider."""
    provider_name: str
    sample_results: List[SampleResult] = field(default_factory=list)
    aggregate_metrics: Optional[Dict] = None
    total_processing_time: float = 0.0
    successful_samples: int = 0
    failed_samples: int = 0


@dataclass
class EvaluationReport:
    """Complete evaluation report."""
    timestamp: str
    provider_results: Dict[str, ProviderResult] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert report to dictionary for JSON serialization."""
        return {
            "timestamp": self.timestamp,
            "providers": {
                name: {
                    "provider_name": result.provider_name,
                    "aggregate_metrics": result.aggregate_metrics,
                    "total_processing_time_seconds": round(result.total_processing_time, 2),
                    "successful_samples": result.successful_samples,
                    "failed_samples": result.failed_samples,
                    "samples": [
                        {
                            "audio_file": s.audio_file,
                            "reference_text": s.reference_text,
                            "hypothesis_text": s.hypothesis_text,
                            "metrics": s.metrics,
                            "processing_time_seconds": round(s.processing_time_seconds, 2),
                            "error": s.error,
                        }
                        for s in result.sample_results
                    ]
                }
                for name, result in self.provider_results.items()
            }
        }


class EvaluationRunner:
    """
    Main runner for evaluating speech-to-text providers.
    
    This class orchestrates:
    1. Loading ground truth data
    2. Running transcription with each provider
    3. Computing evaluation metrics
    4. Generating reports
    """
    
    def __init__(self, config: Optional[EvaluationConfig] = None):
        """
        Initialize the evaluation runner.
        
        Args:
            config: Evaluation configuration. If None, loads default config.
        """
        self.config = config or load_config()
        self.evaluator = JiwerEvaluator(normalize=True, lowercase=True)
        self._providers: Dict[str, BaseTranscriptionProvider] = {}
        
    def register_provider(self, provider: BaseTranscriptionProvider) -> None:
        """
        Register a transcription provider.
        
        Args:
            provider: Provider instance to register.
        """
        self._providers[provider.name] = provider
        
    def setup_default_providers(self) -> None:
        """Set up default providers based on configuration."""
        if "whisper" in self.config.providers_to_evaluate:
            whisper = WhisperProvider(
                model_name=self.config.whisper.model_name,
                device=self.config.whisper.device,
                torch_dtype=self.config.whisper.torch_dtype,
                language=self.config.whisper.language,
            )
            self.register_provider(whisper)
        
        # Azure Speech Realtime provider
        if "azure_speech_realtime" in self.config.providers_to_evaluate:
            if self.config.azure_speech.subscription_key:
                azure_realtime = AzureSpeechRealtimeProvider(
                    subscription_key=self.config.azure_speech.subscription_key,
                    region=self.config.azure_speech.region,
                    language=self.config.azure_speech.language,
                    phrase_list=self.config.azure_speech.phrase_list,
                    endpoint_id=self.config.azure_speech.endpoint_id or None,
                )
                self.register_provider(azure_realtime)
            else:
                print("Warning: Azure Speech Realtime provider skipped - no subscription key configured")
        
        # Azure Speech Fast Transcription provider
        if "azure_speech_fast" in self.config.providers_to_evaluate:
            if self.config.azure_speech.subscription_key:
                azure_fast = AzureSpeechFastProvider(
                    subscription_key=self.config.azure_speech.subscription_key,
                    region=self.config.azure_speech.region,
                    language=self.config.azure_speech.language,
                )
                self.register_provider(azure_fast)
            else:
                print("Warning: Azure Speech Fast provider skipped - no subscription key configured")
        
        # Azure Speech Container provider
        if "azure_speech_container" in self.config.providers_to_evaluate:
            azure_container = AzureSpeechContainerProvider(
                host=self.config.azure_speech_container.host,
                port=self.config.azure_speech_container.port,
                language=self.config.azure_speech_container.language,
                phrase_list=self.config.azure_speech_container.phrase_list,
                endpoint_id=self.config.azure_speech_container.endpoint_id or None,
            )
            self.register_provider(azure_container)
    
    def load_ground_truth(self) -> Dict[str, str]:
        """
        Load ground truth transcriptions.
        
        Expected format:
        {
            "audio_file.wav": "reference transcription text",
            ...
        }
        
        Returns:
            Dictionary mapping audio file names to reference transcriptions.
        """
        gt_path = Path(self.config.ground_truth_file)
        if not gt_path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {gt_path}")
        
        with open(gt_path, "r", encoding="utf-8") as f:
            return json.load(f)
    
    def run_evaluation(self) -> EvaluationReport:
        """
        Run full evaluation across all providers and samples.
        
        Returns:
            EvaluationReport with results for all providers.
        """
        # Load ground truth
        ground_truth = self.load_ground_truth()
        
        # Initialize report
        report = EvaluationReport(
            timestamp=datetime.now().isoformat()
        )
        
        # Evaluate each provider
        for provider_name, provider in self._providers.items():
            print(f"\n{'='*60}")
            print(f"Evaluating: {provider_name}")
            print(f"{'='*60}")
            
            provider_result = ProviderResult(provider_name=provider_name)
            
            references = []
            hypotheses = []
            
            for audio_file, reference_text in ground_truth.items():
                audio_path = Path(self.config.audio_dir) / audio_file
                
                if not audio_path.exists():
                    print(f"  Warning: Audio file not found: {audio_path}")
                    provider_result.failed_samples += 1
                    provider_result.sample_results.append(SampleResult(
                        audio_file=audio_file,
                        reference_text=reference_text,
                        hypothesis_text="",
                        metrics={},
                        processing_time_seconds=0,
                        error=f"Audio file not found: {audio_path}"
                    ))
                    continue
                
                print(f"  Processing: {audio_file}")
                
                # Transcribe
                result = provider.transcribe(str(audio_path))
                
                if result.error:
                    print(f"    Error: {result.error}")
                    provider_result.failed_samples += 1
                    provider_result.sample_results.append(SampleResult(
                        audio_file=audio_file,
                        reference_text=reference_text,
                        hypothesis_text="",
                        metrics={},
                        processing_time_seconds=result.processing_time_seconds,
                        error=result.error
                    ))
                    continue
                
                # Evaluate single sample
                metrics = self.evaluator.evaluate(reference_text, result.text)
                
                sample_result = SampleResult(
                    audio_file=audio_file,
                    reference_text=reference_text,
                    hypothesis_text=result.text,
                    metrics=metrics.to_dict(),
                    processing_time_seconds=result.processing_time_seconds
                )
                
                provider_result.sample_results.append(sample_result)
                provider_result.total_processing_time += result.processing_time_seconds
                provider_result.successful_samples += 1
                
                # Collect for aggregate metrics
                references.append(reference_text)
                hypotheses.append(result.text)
                
                print(f"    Reference:  {reference_text}")
                print(f"    Recognized: {result.text}")
                print(f"    WER: {metrics.wer:.2%}, CER: {metrics.cer:.2%}")
            
            # Compute aggregate metrics
            if references:
                aggregate = self.evaluator.evaluate_batch(references, hypotheses)
                provider_result.aggregate_metrics = aggregate.to_dict()
            
            report.provider_results[provider_name] = provider_result
        
        return report
    
    def save_report(self, report: EvaluationReport, output_path: Optional[str] = None) -> str:
        """
        Save evaluation report to JSON file.
        
        Args:
            report: Evaluation report to save.
            output_path: Optional custom output path.
            
        Returns:
            Path to saved report file.
        """
        if output_path is None:
            os.makedirs(self.config.output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(
                self.config.output_dir, 
                f"evaluation_report_{timestamp}.json"
            )
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
        
        return output_path


def print_results_table(report: EvaluationReport) -> None:
    """Print evaluation results in a formatted table."""
    print("\n")
    print("=" * 100)
    print("EVALUATION RESULTS SUMMARY")
    print("=" * 100)
    
    # Header
    headers = ["Provider", "WER", "MER", "WIL", "WIP", "CER", "Samples", "Time (s)"]
    col_widths = [20, 10, 10, 10, 10, 10, 10, 10]
    
    header_row = " | ".join(h.center(w) for h, w in zip(headers, col_widths))
    print(header_row)
    print("-" * len(header_row))
    
    # Data rows
    for provider_name, result in report.provider_results.items():
        if result.aggregate_metrics:
            m = result.aggregate_metrics
            row = [
                provider_name[:20],
                f"{m['wer']:.2%}",
                f"{m['mer']:.2%}",
                f"{m['wil']:.2%}",
                f"{m['wip']:.2%}",
                f"{m['cer']:.2%}",
                str(result.successful_samples),
                f"{result.total_processing_time:.1f}",
            ]
        else:
            row = [
                provider_name[:20],
                "N/A", "N/A", "N/A", "N/A", "N/A",
                "0",
                "0.0",
            ]
        
        row_str = " | ".join(v.center(w) for v, w in zip(row, col_widths))
        print(row_str)
    
    print("=" * 100)
    
    # Detailed per-sample results
    print("\nPER-SAMPLE RESULTS:")
    print("-" * 100)
    
    for provider_name, result in report.provider_results.items():
        print(f"\n{provider_name}:")
        
        sample_headers = ["Audio File", "WER", "CER", "Time (s)", "Status"]
        sample_widths = [40, 12, 12, 12, 15]
        
        sample_header_row = " | ".join(h.center(w) for h, w in zip(sample_headers, sample_widths))
        print(sample_header_row)
        print("-" * len(sample_header_row))
        
        for sample in result.sample_results:
            if sample.error:
                row = [
                    sample.audio_file[:40],
                    "N/A",
                    "N/A",
                    f"{sample.processing_time_seconds:.1f}",
                    "FAILED"
                ]
            else:
                row = [
                    sample.audio_file[:40],
                    f"{sample.metrics['wer']:.2%}",
                    f"{sample.metrics['cer']:.2%}",
                    f"{sample.processing_time_seconds:.1f}",
                    "OK"
                ]
            
            row_str = " | ".join(v.center(w) for v, w in zip(row, sample_widths))
            print(row_str)


def main():
    """Main entry point for the evaluation script."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Evaluate speech-to-text models"
    )
    parser.add_argument(
        "--audio-dir",
        default="audio_samples",
        help="Directory containing audio files"
    )
    parser.add_argument(
        "--ground-truth",
        default="ground_truth.json",
        help="Path to ground truth JSON file"
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory for output files"
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        #default=["azure_speech_realtime"],
        #default=["azure_speech_fast"],
        #default=["whisper"],
        default=["azure_speech_container"],
        help="Providers to evaluate"
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cuda", "cpu"],
        help="Device for Whisper model"
    )
    
    args = parser.parse_args()
    
    # Update config from arguments
    config = load_config()
    config.audio_dir = args.audio_dir
    config.ground_truth_file = args.ground_truth
    config.output_dir = args.output_dir
    config.providers_to_evaluate = args.providers
    config.whisper.device = args.device
    
    # Create runner
    runner = EvaluationRunner(config)
    runner.setup_default_providers()
    
    if not runner._providers:
        print("Error: No providers configured. Check your environment variables.")
        return 1
    
    # Run evaluation
    try:
        report = runner.run_evaluation()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1
    
    # Print results
    print_results_table(report)
    
    # Save report
    output_path = runner.save_report(report)
    print(f"\nReport saved to: {output_path}")
    
    # Also print JSON to console
    print("\nJSON Output:")
    print(json.dumps(report.to_dict(), indent=2))
    
    return 0


if __name__ == "__main__":
    exit(main())
