"""Evaluation metrics for medical report generation."""

import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

logger = logging.getLogger(__name__)


class MedicalReportEvaluator:
    """Evaluator for medical report generation."""

    def __init__(
        self,
        rouge_types: List[str] = None,
        bert_model: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
    ) -> None:
        """Initialize the evaluator.

        Args:
            rouge_types: Types of ROUGE metrics to compute
            bert_model: BERT model for semantic similarity
            device: Device to run BERT model on
        """
        self.rouge_types = rouge_types or ["rouge1", "rouge2", "rougeL"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize ROUGE scorer
        self.rouge_scorer = rouge_scorer.RougeScorer(self.rouge_types, use_stemmer=True)
        
        # Initialize BERT model for semantic similarity
        try:
            self.bert_model = SentenceTransformer(bert_model)
            self.bert_model.to(self.device)
            logger.info(f"Loaded BERT model: {bert_model}")
        except Exception as e:
            logger.warning(f"Failed to load BERT model: {e}")
            self.bert_model = None

    def compute_rouge_scores(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """Compute ROUGE scores.

        Args:
            predictions: Generated reports
            references: Reference reports

        Returns:
            Dictionary of ROUGE scores
        """
        rouge_scores = {rouge_type: [] for rouge_type in self.rouge_types}
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            for rouge_type in self.rouge_types:
                rouge_scores[rouge_type].append(scores[rouge_type].fmeasure)
        
        # Compute averages
        avg_scores = {}
        for rouge_type in self.rouge_types:
            avg_scores[f"{rouge_type}_f1"] = np.mean(rouge_scores[rouge_type])
            avg_scores[f"{rouge_type}_std"] = np.std(rouge_scores[rouge_type])
            
        return avg_scores

    def compute_bert_score(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """Compute BERT-based semantic similarity scores.

        Args:
            predictions: Generated reports
            references: Reference reports

        Returns:
            Dictionary of BERT scores
        """
        if self.bert_model is None:
            return {"bert_score": 0.0, "bert_score_std": 0.0}
            
        try:
            # Compute embeddings
            pred_embeddings = self.bert_model.encode(predictions)
            ref_embeddings = self.bert_model.encode(references)
            
            # Compute cosine similarities
            similarities = []
            for pred_emb, ref_emb in zip(pred_embeddings, ref_embeddings):
                similarity = np.dot(pred_emb, ref_emb) / (
                    np.linalg.norm(pred_emb) * np.linalg.norm(ref_emb)
                )
                similarities.append(similarity)
            
            return {
                "bert_score": np.mean(similarities),
                "bert_score_std": np.std(similarities),
            }
            
        except Exception as e:
            logger.warning(f"Failed to compute BERT score: {e}")
            return {"bert_score": 0.0, "bert_score_std": 0.0}

    def compute_length_metrics(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """Compute length-based metrics.

        Args:
            predictions: Generated reports
            references: Reference reports

        Returns:
            Dictionary of length metrics
        """
        pred_lengths = [len(pred.split()) for pred in predictions]
        ref_lengths = [len(ref.split()) for ref in references]
        
        return {
            "pred_length_mean": np.mean(pred_lengths),
            "pred_length_std": np.std(pred_lengths),
            "ref_length_mean": np.mean(ref_lengths),
            "ref_length_std": np.std(ref_lengths),
            "length_ratio_mean": np.mean([p / r if r > 0 else 0 for p, r in zip(pred_lengths, ref_lengths)]),
        }

    def compute_clinical_accuracy(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """Compute clinical accuracy metrics.

        Args:
            predictions: Generated reports
            references: Reference reports

        Returns:
            Dictionary of clinical accuracy metrics
        """
        # Simple keyword-based clinical accuracy
        clinical_keywords = [
            "findings", "impression", "recommend", "normal", "abnormal",
            "acute", "chronic", "mass", "lesion", "fracture", "pneumonia",
            "stroke", "cancer", "tumor", "infection", "inflammation"
        ]
        
        pred_keywords = []
        ref_keywords = []
        
        for pred, ref in zip(predictions, references):
            pred_lower = pred.lower()
            ref_lower = ref.lower()
            
            pred_kw = [kw for kw in clinical_keywords if kw in pred_lower]
            ref_kw = [kw for kw in clinical_keywords if kw in ref_lower]
            
            pred_keywords.append(pred_kw)
            ref_keywords.append(ref_kw)
        
        # Compute keyword overlap
        overlaps = []
        for pred_kw, ref_kw in zip(pred_keywords, ref_keywords):
            if len(ref_kw) > 0:
                overlap = len(set(pred_kw) & set(ref_kw)) / len(set(ref_kw))
                overlaps.append(overlap)
            else:
                overlaps.append(0.0)
        
        return {
            "clinical_keyword_overlap": np.mean(overlaps),
            "clinical_keyword_overlap_std": np.std(overlaps),
        }

    def evaluate(
        self, predictions: List[str], references: List[str]
    ) -> Dict[str, float]:
        """Evaluate generated reports against references.

        Args:
            predictions: Generated reports
            references: Reference reports

        Returns:
            Dictionary of evaluation metrics
        """
        if len(predictions) != len(references):
            raise ValueError("Predictions and references must have the same length")
        
        logger.info(f"Evaluating {len(predictions)} reports")
        
        # Compute all metrics
        results = {}
        
        # ROUGE scores
        rouge_scores = self.compute_rouge_scores(predictions, references)
        results.update(rouge_scores)
        
        # BERT scores
        bert_scores = self.compute_bert_score(predictions, references)
        results.update(bert_scores)
        
        # Length metrics
        length_metrics = self.compute_length_metrics(predictions, references)
        results.update(length_metrics)
        
        # Clinical accuracy
        clinical_metrics = self.compute_clinical_accuracy(predictions, references)
        results.update(clinical_metrics)
        
        logger.info("Evaluation completed")
        return results

    def evaluate_single(
        self, prediction: str, reference: str
    ) -> Dict[str, float]:
        """Evaluate a single prediction against a reference.

        Args:
            prediction: Generated report
            reference: Reference report

        Returns:
            Dictionary of evaluation metrics
        """
        return self.evaluate([prediction], [reference])

    def print_results(self, results: Dict[str, float]) -> None:
        """Print evaluation results in a formatted way.

        Args:
            results: Dictionary of evaluation metrics
        """
        print("\n" + "="*50)
        print("MEDICAL REPORT GENERATION EVALUATION RESULTS")
        print("="*50)
        
        # ROUGE scores
        print("\nROUGE Scores:")
        for metric in ["rouge1_f1", "rouge2_f1", "rougeL_f1"]:
            if metric in results:
                print(f"  {metric}: {results[metric]:.4f} ± {results[metric.replace('_f1', '_std')]:.4f}")
        
        # BERT score
        print(f"\nSemantic Similarity (BERT):")
        print(f"  bert_score: {results.get('bert_score', 0):.4f} ± {results.get('bert_score_std', 0):.4f}")
        
        # Length metrics
        print(f"\nLength Metrics:")
        print(f"  Prediction length: {results.get('pred_length_mean', 0):.1f} ± {results.get('pred_length_std', 0):.1f}")
        print(f"  Reference length: {results.get('ref_length_mean', 0):.1f} ± {results.get('ref_length_std', 0):.1f}")
        print(f"  Length ratio: {results.get('length_ratio_mean', 0):.3f}")
        
        # Clinical accuracy
        print(f"\nClinical Accuracy:")
        print(f"  Keyword overlap: {results.get('clinical_keyword_overlap', 0):.4f} ± {results.get('clinical_keyword_overlap_std', 0):.4f}")
        
        print("="*50)


class MetricsTracker:
    """Track metrics during training and evaluation."""

    def __init__(self) -> None:
        """Initialize the metrics tracker."""
        self.metrics: Dict[str, List[float]] = {}
        self.current_epoch = 0

    def update(self, metrics: Dict[str, float]) -> None:
        """Update metrics.

        Args:
            metrics: Dictionary of metric values
        """
        for key, value in metrics.items():
            if key not in self.metrics:
                self.metrics[key] = []
            self.metrics[key].append(value)

    def get_average(self, metric_name: str) -> float:
        """Get average value of a metric.

        Args:
            metric_name: Name of the metric

        Returns:
            Average value
        """
        if metric_name not in self.metrics:
            return 0.0
        return np.mean(self.metrics[metric_name])

    def get_best(self, metric_name: str, mode: str = "max") -> float:
        """Get best value of a metric.

        Args:
            metric_name: Name of the metric
            mode: "max" or "min"

        Returns:
            Best value
        """
        if metric_name not in self.metrics:
            return 0.0
        
        if mode == "max":
            return max(self.metrics[metric_name])
        else:
            return min(self.metrics[metric_name])

    def reset(self) -> None:
        """Reset all metrics."""
        self.metrics = {}
        self.current_epoch = 0

    def get_summary(self) -> Dict[str, float]:
        """Get summary of all metrics.

        Returns:
            Dictionary of metric summaries
        """
        summary = {}
        for metric_name, values in self.metrics.items():
            summary[f"{metric_name}_mean"] = np.mean(values)
            summary[f"{metric_name}_std"] = np.std(values)
            summary[f"{metric_name}_min"] = np.min(values)
            summary[f"{metric_name}_max"] = np.max(values)
        return summary
