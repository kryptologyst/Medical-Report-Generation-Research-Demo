"""Streamlit demo for medical report generation."""

import logging
import sys
from pathlib import Path

import streamlit as st
import torch

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.report_generator import MedicalReportGenerator, create_generator
from utils.deidentification import Deidentifier

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="Medical Report Generation - Research Demo",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .disclaimer {
        background-color: #ffebee;
        border: 1px solid #f44336;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
        color: #c62828;
        font-weight: bold;
    }
    .model-info {
        background-color: #f5f5f5;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .generated-report {
        background-color: #e8f5e8;
        border: 1px solid #4caf50;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "generator" not in st.session_state:
    st.session_state.generator = None
if "deidentifier" not in st.session_state:
    st.session_state.deidentifier = None


def initialize_components(model_name: str, device: str) -> None:
    """Initialize the generator and de-identifier."""
    try:
        with st.spinner("Loading model..."):
            st.session_state.generator = create_generator(
                model_name, device=device, seed=42
            )
            st.session_state.deidentifier = Deidentifier()
        st.success("Model loaded successfully!")
    except Exception as e:
        st.error(f"Failed to load model: {e}")


def main() -> None:
    """Main Streamlit app."""
    # Header
    st.markdown('<h1 class="main-header">🏥 Medical Report Generation</h1>', unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
        ⚠️ IMPORTANT DISCLAIMER: This is a research demo for educational purposes only. 
        NOT for clinical use. Do not use for medical diagnosis or treatment decisions.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Configuration")
        
        # Model selection
        model_options = {
            "BioGPT": "biogpt",
            "ClinicalBERT": "clinicalbert", 
            "T5": "t5",
            "DistilGPT2": "distilgpt2",
        }
        
        selected_model = st.selectbox(
            "Select Model",
            options=list(model_options.keys()),
            index=0,
            help="Choose the model for report generation"
        )
        
        model_key = model_options[selected_model]
        
        # Device selection
        device_options = ["auto", "cpu"]
        if torch.cuda.is_available():
            device_options.append("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device_options.append("mps")
            
        device = st.selectbox(
            "Device",
            options=device_options,
            index=0,
            help="Select the device to run the model on"
        )
        
        if device == "auto":
            device = None
        
        # De-identification
        enable_deid = st.checkbox(
            "Enable De-identification",
            value=True,
            help="Remove personally identifiable information from input text"
        )
        
        # Generation parameters
        st.header("Generation Parameters")
        
        max_length = st.slider(
            "Max Length",
            min_value=50,
            max_value=500,
            value=200,
            help="Maximum length of generated text"
        )
        
        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=2.0,
            value=0.8,
            step=0.1,
            help="Controls randomness in generation"
        )
        
        top_p = st.slider(
            "Top-p",
            min_value=0.1,
            max_value=1.0,
            value=0.95,
            step=0.05,
            help="Nucleus sampling parameter"
        )
        
        top_k = st.slider(
            "Top-k",
            min_value=1,
            max_value=100,
            value=50,
            help="Top-k sampling parameter"
        )
        
        # Load model button
        if st.button("Load Model", type="primary"):
            initialize_components(model_key, device)
    
    # Main content
    if st.session_state.generator is None:
        st.info("Please load a model from the sidebar to get started.")
        return
    
    # Model info
    model_info = st.session_state.generator.get_model_info()
    st.markdown(f"""
    <div class="model-info">
        <h3>Model Information</h3>
        <p><strong>Model:</strong> {model_info.get('model_name', 'Unknown')}</p>
        <p><strong>Device:</strong> {model_info.get('device', 'Unknown')}</p>
        <p><strong>Parameters:</strong> {model_info.get('num_parameters', 0):,}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Input section
    st.header("Clinical Input")
    
    # Sample inputs
    sample_inputs = [
        "Patient is a 68-year-old male with a history of smoking presenting with shortness of breath and chest pain.",
        "45-year-old female with acute onset of severe headache and neck stiffness. Patient reports photophobia and fever.",
        "32-year-old male involved in motor vehicle accident. Patient complains of lower back pain and difficulty walking.",
    ]
    
    if st.button("Load Sample Input"):
        st.session_state.sample_input = sample_inputs[0]
    
    # Text input
    clinical_input = st.text_area(
        "Enter clinical input text:",
        value=st.session_state.get("sample_input", ""),
        height=100,
        help="Enter the clinical information or findings to generate a report from"
    )
    
    # De-identification preview
    if enable_deid and clinical_input:
        st.subheader("De-identification Preview")
        deidentified_input = st.session_state.deidentifier.deidentify(clinical_input)
        
        if deidentified_input != clinical_input:
            st.warning("PII detected and removed:")
            st.text(deidentified_input)
            clinical_input = deidentified_input
        else:
            st.success("No PII detected")
    
    # Generate button
    if st.button("Generate Report", type="primary", disabled=not clinical_input):
        if not clinical_input.strip():
            st.error("Please enter clinical input text.")
            return
        
        try:
            with st.spinner("Generating report..."):
                # Generate report
                report = st.session_state.generator.generate_report(
                    clinical_input,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    do_sample=True,
                )
            
            # Display results
            st.header("Generated Report")
            st.markdown(f"""
            <div class="generated-report">
                {report}
            </div>
            """, unsafe_allow_html=True)
            
            # Download button
            st.download_button(
                label="Download Report",
                data=report,
                file_name="generated_report.txt",
                mime="text/plain",
            )
            
        except Exception as e:
            st.error(f"Failed to generate report: {e}")
            logger.error(f"Generation error: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.8rem;">
        Medical Report Generation - Research Demo | 
        <a href="https://github.com/example/medical-report-generation">GitHub</a> |
        <a href="DISCLAIMER.md">Disclaimer</a>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
