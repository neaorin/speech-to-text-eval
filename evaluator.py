"""Evaluation metrics using jiwer library for speech-to-text assessment."""

from dataclasses import dataclass
from typing import Dict, List, Optional
import jiwer


@dataclass
class EvaluationMetrics:
    """
    Container for all jiwer evaluation metrics.
    
    Attributes:
        wer: Word Error Rate - proportion of words incorrectly transcribed.
        mer: Match Error Rate - proportion of matching errors.
        wil: Word Information Lost - amount of word information lost.
        wip: Word Information Preserved - amount of word information preserved.
        cer: Character Error Rate - proportion of characters incorrectly transcribed.
        
        Additional statistics:
        - substitutions, deletions, insertions: Word-level error counts
        - hits: Number of correctly matched words
        - reference_length: Total words in reference
        - hypothesis_length: Total words in hypothesis
    """
    wer: float
    mer: float
    wil: float
    wip: float
    cer: float
    
    # Word-level statistics
    substitutions: int
    deletions: int
    insertions: int
    hits: int
    reference_length: int
    hypothesis_length: int
    
    def to_dict(self) -> Dict:
        """Convert metrics to dictionary."""
        return {
            "wer": round(self.wer, 4),
            "mer": round(self.mer, 4),
            "wil": round(self.wil, 4),
            "wip": round(self.wip, 4),
            "cer": round(self.cer, 4),
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "hits": self.hits,
            "reference_length": self.reference_length,
            "hypothesis_length": self.hypothesis_length,
        }


class JiwerEvaluator:
    """
    Evaluator using the jiwer library to compute speech recognition metrics.
    
    This evaluator computes all standard metrics:
    - WER (Word Error Rate): (S + D + I) / N
    - MER (Match Error Rate): (S + D + I) / (S + D + C)
    - WIL (Word Information Lost): 1 - (C / N) * (C / P)
    - WIP (Word Information Preserved): (C / N) * (C / P)
    - CER (Character Error Rate): Character-level WER
    
    Where:
        S = Substitutions, D = Deletions, I = Insertions
        C = Correct (Hits), N = Reference length, P = Hypothesis length
    """
    
    def __init__(self, normalize: bool = True, lowercase: bool = True):
        """
        Initialize the evaluator.
        
        Args:
            normalize: Whether to apply text normalization.
            lowercase: Whether to convert to lowercase before evaluation.
        """
        self._normalize = normalize
        self._lowercase = lowercase
        
        # Build transformation pipeline for word-level metrics
        word_transforms = []
        if lowercase:
            word_transforms.append(jiwer.ToLowerCase())
        if normalize:
            word_transforms.extend([
                jiwer.RemoveMultipleSpaces(),
                jiwer.Strip(),
                jiwer.RemovePunctuation(),
            ])
        # Must end with ReduceToListOfListOfWords for process_words
        word_transforms.append(jiwer.ReduceToListOfListOfWords())
        self._word_transform = jiwer.Compose(word_transforms)
        
        # Build transformation pipeline for character-level metrics
        char_transforms = []
        if lowercase:
            char_transforms.append(jiwer.ToLowerCase())
        if normalize:
            char_transforms.extend([
                jiwer.RemoveMultipleSpaces(),
                jiwer.Strip(),
                jiwer.RemovePunctuation(),
            ])
        # Must end with ReduceToListOfListOfChars for CER
        char_transforms.append(jiwer.ReduceToListOfListOfChars())
        self._char_transform = jiwer.Compose(char_transforms)
    
    def evaluate(
        self,
        reference: str,
        hypothesis: str
    ) -> EvaluationMetrics:
        """
        Evaluate a single transcription against the reference.
        
        Args:
            reference: Ground truth transcription.
            hypothesis: Model's transcription output.
            
        Returns:
            EvaluationMetrics with all computed metrics.
        """
        # Handle empty strings
        if not reference.strip() or not hypothesis.strip():
            return EvaluationMetrics(
                wer=1.0 if reference.strip() else 0.0,
                mer=1.0 if reference.strip() else 0.0,
                wil=1.0 if reference.strip() else 0.0,
                wip=0.0,
                cer=1.0 if reference.strip() else 0.0,
                substitutions=0,
                deletions=len(reference.split()) if reference.strip() else 0,
                insertions=len(hypothesis.split()) if hypothesis.strip() else 0,
                hits=0,
                reference_length=len(reference.split()),
                hypothesis_length=len(hypothesis.split()),
            )
        
        # Compute word-level metrics using jiwer's process_words
        output = jiwer.process_words(
            reference,
            hypothesis,
            reference_transform=self._word_transform,
            hypothesis_transform=self._word_transform,
        )
        
        # Compute character-level error rate
        cer = jiwer.cer(
            reference,
            hypothesis,
            reference_transform=self._char_transform,
            hypothesis_transform=self._char_transform,
        )
        
        return EvaluationMetrics(
            wer=output.wer,
            mer=output.mer,
            wil=output.wil,
            wip=output.wip,
            cer=cer,
            substitutions=output.substitutions,
            deletions=output.deletions,
            insertions=output.insertions,
            hits=output.hits,
            reference_length=sum(len(ref) for ref in output.references),
            hypothesis_length=sum(len(hyp) for hyp in output.hypotheses),
        )
    
    def evaluate_batch(
        self,
        references: List[str],
        hypotheses: List[str]
    ) -> EvaluationMetrics:
        """
        Evaluate multiple transcriptions together (aggregate metrics).
        
        Args:
            references: List of ground truth transcriptions.
            hypotheses: List of model transcription outputs.
            
        Returns:
            EvaluationMetrics with aggregate metrics across all samples.
        """
        if len(references) != len(hypotheses):
            raise ValueError(
                f"Number of references ({len(references)}) must match "
                f"number of hypotheses ({len(hypotheses)})"
            )
        
        if not references:
            raise ValueError("Cannot evaluate empty batch")
        
        # Compute word-level metrics across all samples
        output = jiwer.process_words(
            references,
            hypotheses,
            reference_transform=self._word_transform,
            hypothesis_transform=self._word_transform,
        )
        
        # Compute character-level error rate
        cer = jiwer.cer(
            references,
            hypotheses,
            reference_transform=self._char_transform,
            hypothesis_transform=self._char_transform,
        )
        
        return EvaluationMetrics(
            wer=output.wer,
            mer=output.mer,
            wil=output.wil,
            wip=output.wip,
            cer=cer,
            substitutions=output.substitutions,
            deletions=output.deletions,
            insertions=output.insertions,
            hits=output.hits,
            reference_length=sum(len(ref) for ref in output.references),
            hypothesis_length=sum(len(hyp) for hyp in output.hypotheses),
        )
