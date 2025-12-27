"""Medical Report Generation Models.

This module contains implementations of various models for medical report generation,
including BioGPT, ClinicalBERT, T5, and other transformer-based models.
"""

import logging
import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

logger = logging.getLogger(__name__)


class BaseReportGenerator:
    """Base class for medical report generators."""

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Initialize the base report generator.

        Args:
            model_name: Name of the pretrained model to use
            device: Device to run the model on (auto-detected if None)
            seed: Random seed for reproducibility
            **kwargs: Additional arguments passed to model initialization
        """
        self.model_name = model_name
        self.seed = seed
        self.device = self._get_device(device)
        
        # Set random seeds for reproducibility
        self._set_seeds(seed)
        
        # Initialize model and tokenizer
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        
        logger.info(f"Initializing {self.__class__.__name__} with model: {model_name}")
        logger.info(f"Using device: {self.device}")

    def _get_device(self, device: Optional[str]) -> str:
        """Get the best available device."""
        if device is not None:
            return device
            
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _set_seeds(self, seed: int) -> None:
        """Set random seeds for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)

    def load_model(self) -> None:
        """Load the model and tokenizer. To be implemented by subclasses."""
        raise NotImplementedError

    def generate_report(
        self,
        clinical_input: str,
        max_length: int = 200,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 50,
        do_sample: bool = True,
        **kwargs: Any,
    ) -> str:
        """Generate a medical report from clinical input.

        Args:
            clinical_input: Input clinical text
            max_length: Maximum length of generated text
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            do_sample: Whether to use sampling
            **kwargs: Additional generation parameters

        Returns:
            Generated medical report
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model and tokenizer must be loaded first")

        # Tokenize input
        inputs = self.tokenizer.encode(clinical_input, return_tensors="pt")
        inputs = inputs.to(self.device)

        # Generate text
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
                **kwargs,
            )

        # Decode output
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove input from output
        if generated_text.startswith(clinical_input):
            generated_text = generated_text[len(clinical_input):].strip()
            
        return generated_text

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        if self.model is None:
            return {"status": "not_loaded"}
            
        return {
            "model_name": self.model_name,
            "device": self.device,
            "num_parameters": sum(p.numel() for p in self.model.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
        }


class CausalLMReportGenerator(BaseReportGenerator):
    """Report generator using causal language models (GPT-style)."""

    def load_model(self) -> None:
        """Load the causal language model and tokenizer."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
            
            # Set pad token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Successfully loaded {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            raise


class Seq2SeqReportGenerator(BaseReportGenerator):
    """Report generator using sequence-to-sequence models (T5-style)."""

    def load_model(self) -> None:
        """Load the sequence-to-sequence model and tokenizer."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Successfully loaded {self.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            raise

    def generate_report(
        self,
        clinical_input: str,
        max_length: int = 200,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 50,
        do_sample: bool = True,
        **kwargs: Any,
    ) -> str:
        """Generate a medical report from clinical input using seq2seq model."""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model and tokenizer must be loaded first")

        # Tokenize input
        inputs = self.tokenizer.encode(clinical_input, return_tensors="pt")
        inputs = inputs.to(self.device)

        # Generate text
        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                **kwargs,
            )

        # Decode output
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text


class MedicalReportGenerator:
    """Main interface for medical report generation."""

    def __init__(
        self,
        model_name: str = "microsoft/BioGPT",
        model_type: str = "causal",
        device: Optional[str] = None,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        """Initialize the medical report generator.

        Args:
            model_name: Name of the pretrained model to use
            model_type: Type of model ("causal" or "seq2seq")
            device: Device to run the model on
            seed: Random seed for reproducibility
            **kwargs: Additional arguments
        """
        self.model_name = model_name
        self.model_type = model_type
        
        # Initialize the appropriate generator
        if model_type == "causal":
            self.generator = CausalLMReportGenerator(
                model_name=model_name,
                device=device,
                seed=seed,
                **kwargs,
            )
        elif model_type == "seq2seq":
            self.generator = Seq2SeqReportGenerator(
                model_name=model_name,
                device=device,
                seed=seed,
                **kwargs,
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        # Load the model
        self.generator.load_model()

    def generate_report(
        self,
        clinical_input: str,
        max_length: int = 200,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 50,
        do_sample: bool = True,
        **kwargs: Any,
    ) -> str:
        """Generate a medical report from clinical input.

        Args:
            clinical_input: Input clinical text
            max_length: Maximum length of generated text
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            do_sample: Whether to use sampling
            **kwargs: Additional generation parameters

        Returns:
            Generated medical report
        """
        return self.generator.generate_report(
            clinical_input=clinical_input,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=do_sample,
            **kwargs,
        )

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return self.generator.get_model_info()


# Model registry for easy access
MODEL_REGISTRY = {
    "biogpt": {
        "name": "microsoft/BioGPT",
        "type": "causal",
        "description": "Microsoft's biomedical language model",
    },
    "clinicalbert": {
        "name": "emilyalsentzer/Bio_ClinicalBERT",
        "type": "causal",
        "description": "Clinical BERT model",
    },
    "t5": {
        "name": "t5-base",
        "type": "seq2seq",
        "description": "T5 base model for text-to-text tasks",
    },
    "distilgpt2": {
        "name": "distilgpt2",
        "type": "causal",
        "description": "Lightweight GPT-2 for demos",
    },
}


def get_model_config(model_key: str) -> Dict[str, Any]:
    """Get model configuration by key."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key}")
    return MODEL_REGISTRY[model_key]


def create_generator(model_key: str, **kwargs: Any) -> MedicalReportGenerator:
    """Create a report generator using a predefined model configuration."""
    config = get_model_config(model_key)
    return MedicalReportGenerator(
        model_name=config["name"],
        model_type=config["type"],
        **kwargs,
    )
