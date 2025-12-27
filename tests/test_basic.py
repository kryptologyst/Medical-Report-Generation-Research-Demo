"""Test script for medical report generation."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.report_generator import MedicalReportGenerator, create_generator


def test_basic_generation():
    """Test basic report generation functionality."""
    print("Testing Medical Report Generation...")
    
    try:
        # Create generator with lightweight model for testing
        generator = create_generator("distilgpt2", device="cpu", seed=42)
        
        # Test input
        clinical_input = "Patient is a 68-year-old male with chest pain and shortness of breath."
        
        # Generate report
        report = generator.generate_report(
            clinical_input,
            max_length=100,
            temperature=0.8,
            top_p=0.95,
            top_k=50,
        )
        
        print(f"Input: {clinical_input}")
        print(f"Generated Report: {report}")
        
        # Test model info
        model_info = generator.get_model_info()
        print(f"Model Info: {model_info}")
        
        print("✅ Basic generation test passed!")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False


if __name__ == "__main__":
    success = test_basic_generation()
    sys.exit(0 if success else 1)
