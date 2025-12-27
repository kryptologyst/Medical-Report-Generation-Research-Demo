"""Configuration management using OmegaConf."""

from pathlib import Path
from typing import Any, Dict, Optional

from omegaconf import DictConfig, OmegaConf


class ConfigManager:
    """Configuration manager for the medical report generation project."""

    def __init__(self, config_path: Optional[str] = None) -> None:
        """Initialize the configuration manager.

        Args:
            config_path: Path to configuration file
        """
        self.config_path = Path(config_path) if config_path else None
        self.config: Optional[DictConfig] = None
        
        if self.config_path and self.config_path.exists():
            self.load_config()

    def load_config(self, config_path: Optional[str] = None) -> DictConfig:
        """Load configuration from file.

        Args:
            config_path: Path to configuration file

        Returns:
            Loaded configuration
        """
        if config_path:
            self.config_path = Path(config_path)
            
        if not self.config_path or not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
            
        self.config = OmegaConf.load(self.config_path)
        return self.config

    def get_default_config(self) -> DictConfig:
        """Get default configuration.

        Returns:
            Default configuration
        """
        default_config = {
            "model": {
                "name": "microsoft/BioGPT",
                "type": "causal",
                "max_length": 512,
                "temperature": 0.8,
                "top_p": 0.95,
                "top_k": 50,
                "do_sample": True,
            },
            "data": {
                "max_length": 512,
                "batch_size": 8,
                "seed": 42,
            },
            "training": {
                "learning_rate": 5e-5,
                "num_epochs": 3,
                "warmup_steps": 100,
                "weight_decay": 0.01,
                "gradient_accumulation_steps": 1,
            },
            "evaluation": {
                "rouge_types": ["rouge1", "rouge2", "rougeL"],
                "bert_model": "all-MiniLM-L6-v2",
            },
            "deidentification": {
                "enabled": True,
                "use_presidio": True,
            },
            "logging": {
                "level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            },
        }
        
        return OmegaConf.create(default_config)

    def save_config(self, config: DictConfig, output_path: str) -> None:
        """Save configuration to file.

        Args:
            config: Configuration to save
            output_path: Output file path
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        OmegaConf.save(config, output_path)

    def merge_configs(self, base_config: DictConfig, override_config: DictConfig) -> DictConfig:
        """Merge two configurations.

        Args:
            base_config: Base configuration
            override_config: Override configuration

        Returns:
            Merged configuration
        """
        return OmegaConf.merge(base_config, override_config)

    def get_config_value(self, key: str, default: Any = None) -> Any:
        """Get a configuration value by key.

        Args:
            key: Configuration key (dot-separated)
            default: Default value if key not found

        Returns:
            Configuration value
        """
        if self.config is None:
            return default
            
        try:
            return OmegaConf.select(self.config, key)
        except Exception:
            return default
