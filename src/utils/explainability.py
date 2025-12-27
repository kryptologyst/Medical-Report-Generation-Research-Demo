"""Explainability utilities for medical report generation."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, PreTrainedModel

logger = logging.getLogger(__name__)


class AttentionVisualizer:
    """Visualizer for attention patterns in transformer models."""

    def __init__(self, model: PreTrainedModel, tokenizer: Any) -> None:
        """Initialize the attention visualizer.

        Args:
            model: Pre-trained transformer model
            tokenizer: Tokenizer for the model
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    def get_attention_weights(
        self, input_text: str, layer_idx: int = -1, head_idx: Optional[int] = None
    ) -> np.ndarray:
        """Get attention weights for input text.

        Args:
            input_text: Input text
            layer_idx: Layer index to extract attention from
            head_idx: Specific attention head (None for average)

        Returns:
            Attention weights matrix
        """
        # Tokenize input
        inputs = self.tokenizer(input_text, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Get model outputs with attention
        with torch.no_grad():
            outputs = self.model(**inputs, output_attentions=True)
            attentions = outputs.attentions

        # Extract attention from specified layer
        if layer_idx >= len(attentions):
            layer_idx = -1
        attention = attentions[layer_idx].squeeze(0)  # Remove batch dimension

        # Average over heads if no specific head requested
        if head_idx is None:
            attention = attention.mean(dim=0)
        else:
            attention = attention[head_idx]

        return attention.cpu().numpy()

    def plot_attention(
        self,
        input_text: str,
        layer_idx: int = -1,
        head_idx: Optional[int] = None,
        figsize: Tuple[int, int] = (12, 8),
    ) -> plt.Figure:
        """Plot attention weights.

        Args:
            input_text: Input text
            layer_idx: Layer index
            head_idx: Attention head index
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        # Get attention weights
        attention = self.get_attention_weights(input_text, layer_idx, head_idx)

        # Tokenize for labels
        tokens = self.tokenizer.tokenize(input_text)
        tokens = [token.replace("##", "") for token in tokens]

        # Create figure
        fig, ax = plt.subplots(figsize=figsize)

        # Plot attention heatmap
        im = ax.imshow(attention, cmap="Blues", aspect="auto")

        # Set labels
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha="right")
        ax.set_yticklabels(tokens)

        # Add colorbar
        plt.colorbar(im, ax=ax)

        # Set title
        title = f"Attention Weights (Layer {layer_idx})"
        if head_idx is not None:
            title += f", Head {head_idx}"
        ax.set_title(title)

        plt.tight_layout()
        return fig

    def get_attention_summary(self, input_text: str) -> Dict[str, Any]:
        """Get summary of attention patterns.

        Args:
            input_text: Input text

        Returns:
            Dictionary with attention summary
        """
        attention = self.get_attention_weights(input_text)
        tokens = self.tokenizer.tokenize(input_text)

        # Find most attended tokens
        attention_sums = attention.sum(axis=0)
        top_indices = np.argsort(attention_sums)[-5:][::-1]

        summary = {
            "tokens": tokens,
            "attention_sums": attention_sums.tolist(),
            "top_attended_tokens": [tokens[i] for i in top_indices],
            "top_attention_scores": [attention_sums[i] for i in top_indices],
        }

        return summary


class AttributionAnalyzer:
    """Analyzer for input attribution in generated text."""

    def __init__(self, model: PreTrainedModel, tokenizer: Any) -> None:
        """Initialize the attribution analyzer.

        Args:
            model: Pre-trained transformer model
            tokenizer: Tokenizer for the model
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    def compute_gradient_attribution(
        self, input_text: str, target_text: str
    ) -> Dict[str, float]:
        """Compute gradient-based attribution.

        Args:
            input_text: Input text
            target_text: Target text for attribution

        Returns:
            Dictionary with token attributions
        """
        # Tokenize inputs
        input_tokens = self.tokenizer(input_text, return_tensors="pt")
        target_tokens = self.tokenizer(target_text, return_tensors="pt")

        input_tokens = {k: v.to(self.device) for k, v in input_tokens.items()}
        target_tokens = {k: v.to(self.device) for k, v in target_tokens.items()}

        # Enable gradients
        input_tokens["input_ids"].requires_grad_(True)

        # Forward pass
        outputs = self.model(**input_tokens)
        logits = outputs.logits

        # Compute loss (simplified)
        target_logits = logits[0, -len(target_tokens["input_ids"][0]):]
        loss = F.cross_entropy(target_logits, target_tokens["input_ids"][0])

        # Backward pass
        loss.backward()

        # Get gradients
        gradients = input_tokens["input_ids"].grad
        attribution_scores = gradients.abs().mean(dim=0).cpu().numpy()

        # Get token labels
        tokens = self.tokenizer.convert_ids_to_tokens(input_tokens["input_ids"][0])

        # Create attribution dictionary
        attributions = {}
        for token, score in zip(tokens, attribution_scores):
            attributions[token] = float(score)

        return attributions

    def compute_attention_attribution(
        self, input_text: str, generated_text: str
    ) -> Dict[str, float]:
        """Compute attention-based attribution.

        Args:
            input_text: Input text
            generated_text: Generated text

        Returns:
            Dictionary with token attributions
        """
        # Get attention weights
        visualizer = AttentionVisualizer(self.model, self.tokenizer)
        attention = visualizer.get_attention_weights(input_text)

        # Tokenize inputs
        input_tokens = self.tokenizer.tokenize(input_text)
        generated_tokens = self.tokenizer.tokenize(generated_text)

        # Compute attribution scores
        attribution_scores = attention.sum(axis=1)  # Sum over generated tokens

        # Create attribution dictionary
        attributions = {}
        for token, score in zip(input_tokens, attribution_scores):
            attributions[token] = float(score)

        return attributions

    def plot_attribution(
        self,
        input_text: str,
        generated_text: str,
        method: str = "attention",
        figsize: Tuple[int, int] = (12, 6),
    ) -> plt.Figure:
        """Plot attribution scores.

        Args:
            input_text: Input text
            generated_text: Generated text
            method: Attribution method ("attention" or "gradient")
            figsize: Figure size

        Returns:
            Matplotlib figure
        """
        # Compute attributions
        if method == "attention":
            attributions = self.compute_attention_attribution(input_text, generated_text)
        elif method == "gradient":
            attributions = self.compute_gradient_attribution(input_text, generated_text)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Prepare data for plotting
        tokens = list(attributions.keys())
        scores = list(attributions.values())

        # Create figure
        fig, ax = plt.subplots(figsize=figsize)

        # Plot bar chart
        bars = ax.bar(range(len(tokens)), scores, color="skyblue", alpha=0.7)

        # Set labels
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha="right")
        ax.set_ylabel("Attribution Score")
        ax.set_title(f"Token Attribution ({method.title()} Method)")

        # Highlight top attributions
        top_indices = np.argsort(scores)[-3:]
        for idx in top_indices:
            bars[idx].set_color("red")
            bars[idx].set_alpha(0.8)

        plt.tight_layout()
        return fig


class ExplainabilityReport:
    """Generate comprehensive explainability reports."""

    def __init__(self, model: PreTrainedModel, tokenizer: Any) -> None:
        """Initialize the explainability report generator.

        Args:
            model: Pre-trained transformer model
            tokenizer: Tokenizer for the model
        """
        self.model = model
        self.tokenizer = tokenizer
        self.visualizer = AttentionVisualizer(model, tokenizer)
        self.analyzer = AttributionAnalyzer(model, tokenizer)

    def generate_report(
        self,
        input_text: str,
        generated_text: str,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate comprehensive explainability report.

        Args:
            input_text: Input clinical text
            generated_text: Generated report
            output_path: Path to save visualizations

        Returns:
            Dictionary with explainability analysis
        """
        report = {
            "input_text": input_text,
            "generated_text": generated_text,
            "analysis": {},
        }

        try:
            # Attention analysis
            attention_summary = self.visualizer.get_attention_summary(input_text)
            report["analysis"]["attention"] = attention_summary

            # Attribution analysis
            attention_attributions = self.analyzer.compute_attention_attribution(
                input_text, generated_text
            )
            report["analysis"]["attribution"] = {
                "attention_method": attention_attributions,
            }

            # Create visualizations
            if output_path:
                output_path = Path(output_path)
                output_path.mkdir(parents=True, exist_ok=True)

                # Attention heatmap
                fig_attention = self.visualizer.plot_attention(input_text)
                fig_attention.savefig(output_path / "attention_heatmap.png", dpi=300, bbox_inches="tight")
                plt.close(fig_attention)

                # Attribution plot
                fig_attr = self.analyzer.plot_attribution(input_text, generated_text)
                fig_attr.savefig(output_path / "attribution.png", dpi=300, bbox_inches="tight")
                plt.close(fig_attr)

                report["visualizations"] = {
                    "attention_heatmap": str(output_path / "attention_heatmap.png"),
                    "attribution": str(output_path / "attribution.png"),
                }

        except Exception as e:
            logger.error(f"Error generating explainability report: {e}")
            report["error"] = str(e)

        return report
