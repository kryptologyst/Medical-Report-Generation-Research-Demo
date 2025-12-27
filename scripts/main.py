"""Main script for medical report generation."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.dataset import MedicalReportDataset
from metrics.evaluation import MedicalReportEvaluator
from models.report_generator import MedicalReportGenerator, create_generator
from utils.config import ConfigManager
from utils.deidentification import Deidentifier


def setup_logging(level: str = "INFO") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("medical_report_generation.log"),
        ],
    )


def main() -> None:
    """Main function for medical report generation."""
    parser = argparse.ArgumentParser(description="Medical Report Generation - Research Demo")
    parser.add_argument("--config", type=str, help="Path to configuration file")
    parser.add_argument("--model", type=str, default="biogpt", help="Model to use")
    parser.add_argument("--input", type=str, help="Input clinical text")
    parser.add_argument("--deid", action="store_true", help="Enable de-identification")
    parser.add_argument("--eval", action="store_true", help="Run evaluation")
    parser.add_argument("--demo", action="store_true", help="Run demo mode")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, help="Device to use (cuda/mps/cpu)")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # Load configuration
    config_manager = ConfigManager(args.config)
    if args.config and Path(args.config).exists():
        config = config_manager.load_config()
    else:
        config = config_manager.get_default_config()
    
    # Override config with command line arguments
    if args.model:
        model_config = config_manager.get_config_value("model", {})
        if args.model in ["biogpt", "clinicalbert", "t5", "distilgpt2"]:
            model_config["name"] = args.model
        config.model = model_config
    
    if args.seed:
        config.data.seed = args.seed
    
    logger.info("Starting Medical Report Generation")
    logger.info(f"Configuration: {config}")
    
    # Initialize components
    try:
        # Create generator
        generator = create_generator(args.model, device=args.device, seed=args.seed)
        logger.info(f"Loaded model: {generator.get_model_info()}")
        
        # Initialize de-identifier if requested
        deidentifier = None
        if args.deid:
            deidentifier = Deidentifier()
            logger.info("De-identification enabled")
        
        # Demo mode
        if args.demo:
            run_demo(generator, deidentifier, config)
        
        # Single input mode
        elif args.input:
            run_single_input(generator, deidentifier, args.input, config)
        
        # Evaluation mode
        elif args.eval:
            run_evaluation(generator, config)
        
        # Default demo
        else:
            run_demo(generator, deidentifier, config)
            
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


def run_demo(generator: MedicalReportGenerator, deidentifier: Optional[Deidentifier], config) -> None:
    """Run demo mode with sample inputs."""
    logger = logging.getLogger(__name__)
    logger.info("Running demo mode")
    
    # Sample clinical inputs
    sample_inputs = [
        "Patient is a 68-year-old male with a history of smoking presenting with shortness of breath and chest pain.",
        "45-year-old female with acute onset of severe headache and neck stiffness. Patient reports photophobia and fever.",
        "32-year-old male involved in motor vehicle accident. Patient complains of lower back pain and difficulty walking.",
    ]
    
    print("\n" + "="*80)
    print("MEDICAL REPORT GENERATION DEMO")
    print("="*80)
    print("⚠️  DISCLAIMER: This is a research demo. NOT for clinical use.")
    print("="*80)
    
    for i, clinical_input in enumerate(sample_inputs, 1):
        print(f"\n--- Sample {i} ---")
        print(f"Clinical Input: {clinical_input}")
        
        # De-identify if requested
        if deidentifier:
            deidentified_input = deidentifier.deidentify(clinical_input)
            print(f"De-identified Input: {deidentified_input}")
            clinical_input = deidentified_input
        
        # Generate report
        try:
            report = generator.generate_report(
                clinical_input,
                max_length=config.model.max_length,
                temperature=config.model.temperature,
                top_p=config.model.top_p,
                top_k=config.model.top_k,
                do_sample=config.model.do_sample,
            )
            
            print(f"Generated Report: {report}")
            
        except Exception as e:
            logger.error(f"Failed to generate report: {e}")
            print(f"Error generating report: {e}")
    
    print("\n" + "="*80)


def run_single_input(generator: MedicalReportGenerator, deidentifier: Optional[Deidentifier], 
                    clinical_input: str, config) -> None:
    """Run single input mode."""
    logger = logging.getLogger(__name__)
    logger.info(f"Processing single input: {clinical_input}")
    
    # De-identify if requested
    if deidentifier:
        deidentified_input = deidentifier.deidentify(clinical_input)
        logger.info(f"De-identified input: {deidentified_input}")
        clinical_input = deidentified_input
    
    # Generate report
    try:
        report = generator.generate_report(
            clinical_input,
            max_length=config.model.max_length,
            temperature=config.model.temperature,
            top_p=config.model.top_p,
            top_k=config.model.top_k,
            do_sample=config.model.do_sample,
        )
        
        print(f"\nClinical Input: {clinical_input}")
        print(f"Generated Report: {report}")
        
    except Exception as e:
        logger.error(f"Failed to generate report: {e}")
        sys.exit(1)


def run_evaluation(generator: MedicalReportGenerator, config) -> None:
    """Run evaluation mode."""
    logger = logging.getLogger(__name__)
    logger.info("Running evaluation mode")
    
    # Load dataset
    dataset = MedicalReportDataset(seed=config.data.seed)
    data = dataset.load_data()
    
    # Initialize evaluator
    evaluator = MedicalReportEvaluator(
        rouge_types=config.evaluation.rouge_types,
        bert_model=config.evaluation.bert_model,
    )
    
    # Generate reports for test set
    test_data = data["test"]
    predictions = []
    references = []
    
    logger.info(f"Generating reports for {len(test_data)} test samples")
    
    for i, sample in enumerate(test_data):
        logger.info(f"Processing sample {i+1}/{len(test_data)}")
        
        try:
            # Generate report
            prediction = generator.generate_report(
                sample["clinical_input"],
                max_length=config.model.max_length,
                temperature=config.model.temperature,
                top_p=config.model.top_p,
                top_k=config.model.top_k,
                do_sample=config.model.do_sample,
            )
            
            predictions.append(prediction)
            references.append(sample["ground_truth"])
            
        except Exception as e:
            logger.error(f"Failed to generate report for sample {i}: {e}")
            predictions.append("")
            references.append(sample["ground_truth"])
    
    # Evaluate
    logger.info("Computing evaluation metrics")
    results = evaluator.evaluate(predictions, references)
    
    # Print results
    evaluator.print_results(results)
    
    # Save results
    import json
    with open("evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info("Evaluation completed. Results saved to evaluation_results.json")


if __name__ == "__main__":
    main()
