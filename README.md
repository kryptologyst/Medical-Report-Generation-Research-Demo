# Medical Report Generation Research Demo

## ⚠️ IMPORTANT DISCLAIMER

**THIS SOFTWARE IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY**

- **NOT FOR CLINICAL USE** - Do not use for medical diagnosis, treatment, or clinical decision-making
- **NOT MEDICAL ADVICE** - This software does not provide medical advice or recommendations
- **NO WARRANTY** - Use at your own risk

This is a demonstration project for academic research and educational purposes. Always consult qualified healthcare professionals for medical diagnosis and treatment decisions.

## Overview

This project demonstrates modern NLP techniques for medical report generation using transformer-based language models. It includes:

- Multiple medical NLP models (BioGPT, ClinicalBERT, T5)
- Comprehensive evaluation metrics (ROUGE, BERTScore, factuality)
- De-identification capabilities for research compliance
- Interactive web demo for report generation
- Explainability features (attention visualization)

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Medical-Report-Generation-Research-Demo.git
cd Medical-Report-Generation-Research-Demo

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"
```

### Basic Usage

```python
from src.models.report_generator import MedicalReportGenerator

# Initialize the generator
generator = MedicalReportGenerator(model_name="microsoft/BioGPT")

# Generate a report from clinical input
clinical_input = "Patient presents with chest pain and shortness of breath..."
report = generator.generate_report(clinical_input)

print(report)
```

### Interactive Demo

```bash
# Launch Streamlit demo
streamlit run demo/streamlit_app.py

# Or launch Gradio demo
python demo/gradio_app.py
```

## Project Structure

```
├── src/                    # Source code
│   ├── models/            # Model implementations
│   ├── data/              # Data processing and loading
│   ├── losses/            # Loss functions
│   ├── metrics/           # Evaluation metrics
│   ├── utils/             # Utility functions
│   ├── train/             # Training scripts
│   └── eval/              # Evaluation scripts
├── configs/               # Configuration files
├── scripts/               # Utility scripts
├── notebooks/             # Jupyter notebooks
├── tests/                 # Test suite
├── assets/                # Generated outputs and visualizations
├── demo/                  # Interactive demos
└── data/                  # Data directory
```

## Models

### Supported Models

- **BioGPT**: Microsoft's biomedical language model
- **ClinicalBERT**: Domain-specific BERT for clinical text
- **T5**: Text-to-text transfer transformer
- **DistilGPT2**: Lightweight GPT-2 variant (for demo purposes)

### Model Selection

Choose models based on your use case:

- **BioGPT**: Best for biomedical text generation
- **ClinicalBERT**: Good for clinical text understanding
- **T5**: Versatile for various NLP tasks
- **DistilGPT2**: Fast inference for demos

## Data

### Synthetic Dataset

The project includes a synthetic medical report dataset for demonstration purposes. This dataset contains:

- Chest X-ray reports
- Radiology findings
- Clinical summaries
- De-identified patient information

### Data Format

```json
{
  "id": "report_001",
  "clinical_input": "Patient presents with...",
  "generated_report": "FINDINGS: ...",
  "ground_truth": "FINDINGS: ...",
  "metadata": {
    "patient_age": "65",
    "patient_sex": "M",
    "exam_type": "chest_xray"
  }
}
```

## Evaluation

### Metrics

- **ROUGE**: Measures overlap with reference text
- **BERTScore**: Semantic similarity using BERT embeddings
- **Factuality**: Consistency with clinical knowledge
- **Clinical Accuracy**: Domain-specific evaluation

### Running Evaluation

```bash
python scripts/evaluate.py --model microsoft/BioGPT --data data/test.json
```

## Configuration

### Model Configuration

```yaml
model:
  name: "microsoft/BioGPT"
  max_length: 512
  temperature: 0.8
  top_p: 0.95
  top_k: 50

generation:
  max_new_tokens: 200
  do_sample: true
  early_stopping: true
```

### Training Configuration

```yaml
training:
  batch_size: 8
  learning_rate: 5e-5
  num_epochs: 3
  warmup_steps: 100
  weight_decay: 0.01
```

## De-identification

The project includes built-in de-identification capabilities:

```python
from src.utils.deidentification import Deidentifier

deidentifier = Deidentifier()
deidentified_text = deidentifier.deidentify(clinical_text)
```

### Supported PII Types

- Names
- Dates
- Phone numbers
- Addresses
- Medical record numbers
- Social security numbers

## Explainability

### Attention Visualization

```python
from src.utils.explainability import AttentionVisualizer

visualizer = AttentionVisualizer(model)
attention_map = visualizer.get_attention_map(input_text, generated_text)
visualizer.plot_attention(attention_map)
```

### Attribution Analysis

```python
from src.utils.explainability import AttributionAnalyzer

analyzer = AttributionAnalyzer(model)
attributions = analyzer.get_attributions(input_text, generated_text)
```

## Development

### Code Quality

```bash
# Format code
black src/ tests/

# Lint code
ruff check src/ tests/

# Type checking
mypy src/

# Run tests
pytest tests/
```

### Pre-commit Hooks

```bash
pre-commit install
pre-commit run --all-files
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{medical_report_generation,
  title={Medical Report Generation - Research Demo},
  author={Kryptologyst},
  year={2025},
  url={https://github.com/kryptologyst/Medical-Report-Generation-Research-Demo}
}
```

## Support

For questions and support:
- Create an issue on GitHub
- Contact the research team
- Check the documentation

## Acknowledgments

- Microsoft Research for BioGPT
- Hugging Face for transformers library
- The medical NLP community for datasets and models

---

**Remember: This is a research demo. Not for clinical use.**
# Medical-Report-Generation-Research-Demo
