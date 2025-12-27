#!/usr/bin/env python3
"""Quick start script for medical report generation."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from models.report_generator import create_generator


def quick_start():
    """Quick start demonstration."""
    print("🏥 Medical Report Generation - Quick Start")
    print("=" * 50)
    print("⚠️  DISCLAIMER: Research demo only. NOT for clinical use.")
    print("=" * 50)
    
    try:
        # Create generator
        print("Loading model...")
        generator = create_generator("distilgpt2", device="cpu", seed=42)
        print("✅ Model loaded successfully!")
        
        # Interactive input
        print("\nEnter clinical input (or press Enter for sample):")
        clinical_input = input().strip()
        
        if not clinical_input:
            clinical_input = "Patient is a 68-year-old male with chest pain and shortness of breath."
            print(f"Using sample input: {clinical_input}")
        
        # Generate report
        print("\nGenerating report...")
        report = generator.generate_report(
            clinical_input,
            max_length=150,
            temperature=0.8,
            top_p=0.95,
            top_k=50,
        )
        
        print(f"\nGenerated Report:\n{report}")
        print("\n✅ Demo completed!")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please install dependencies: pip install -e .")
        sys.exit(1)


if __name__ == "__main__":
    quick_start()
