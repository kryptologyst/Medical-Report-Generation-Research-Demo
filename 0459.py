#!/usr/bin/env python3
"""
Project 459: Medical Report Generation - Research Demo

This is a modernized version of the original medical report generation script.
It now uses a clean, modular architecture with proper error handling, 
de-identification, and evaluation capabilities.

IMPORTANT DISCLAIMER: This is for research and educational purposes only.
NOT for clinical use. Do not use for medical diagnosis or treatment decisions.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from models.report_generator import MedicalReportGenerator, create_generator
from utils.deidentification import Deidentifier


def main():
    """Main function demonstrating medical report generation."""
    print("="*80)
    print("MEDICAL REPORT GENERATION - RESEARCH DEMO")
    print("="*80)
    print("⚠️  DISCLAIMER: This is a research demo. NOT for clinical use.")
    print("="*80)
    
    try:
        # Initialize the generator with BioGPT (or fallback to DistilGPT2)
        print("Loading model...")
        try:
            generator = create_generator("biogpt", device="auto", seed=42)
            print("✅ Loaded BioGPT model")
        except Exception as e:
            print(f"⚠️  BioGPT not available ({e}), using DistilGPT2")
            generator = create_generator("distilgpt2", device="auto", seed=42)
            print("✅ Loaded DistilGPT2 model")
        
        # Initialize de-identifier
        deidentifier = Deidentifier()
        print("✅ De-identification ready")
        
        # Sample clinical input
        clinical_input = (
            "Patient is a 68-year-old male with a history of smoking presenting with "
            "shortness of breath. Chest X-ray shows right upper lobe opacity and mild "
            "pleural effusion. Findings are suspicious for..."
        )
        
        print(f"\nClinical Input:\n{clinical_input}")
        
        # De-identify the input
        deidentified_input = deidentifier.deidentify(clinical_input)
        if deidentified_input != clinical_input:
            print(f"\nDe-identified Input:\n{deidentified_input}")
            clinical_input = deidentified_input
        
        # Generate report
        print("\nGenerating medical report...")
        report = generator.generate_report(
            clinical_input,
            max_length=200,
            temperature=0.8,
            top_p=0.95,
            top_k=50,
            do_sample=True,
        )
        
        print(f"\nGenerated Medical Report:\n{report}")
        
        # Display model information
        model_info = generator.get_model_info()
        print(f"\nModel Information:")
        print(f"  Model: {model_info.get('model_name', 'Unknown')}")
        print(f"  Device: {model_info.get('device', 'Unknown')}")
        print(f"  Parameters: {model_info.get('num_parameters', 0):,}")
        
        print("\n" + "="*80)
        print("Demo completed successfully!")
        print("="*80)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please ensure all dependencies are installed:")
        print("  pip install -e .")
        sys.exit(1)


if __name__ == "__main__":
    main()