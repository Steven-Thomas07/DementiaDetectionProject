import streamlit as st
from PIL import Image
import time
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import shap
import torch

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import predict, predict_with_probs, ResNet18_4class, CLASS_NAMES
import torchvision.transforms as transforms

# Set page config
st.set_page_config(page_title="Alzheimer's Detection", page_icon="🧠", layout="wide")

# Title
st.title("🧠 Alzheimer's Detection – MRI Slice Classifier")

# Sidebar with information
st.sidebar.header("About")
st.sidebar.info(
    "This app uses a deep learning model (ResNet18) to classify MRI brain scans "
    "into four dementia stages: Non-Demented, Very Mild Demented, Mild Demented, and Demented."
)

# Class names for display (more human-readable)
DISPLAY_CLASS_NAMES = ['Non-Demented', 'Very Mild Demented', 'Mild Demented', 'Demented']


def _normalize_map(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    arr_min = float(np.min(arr))
    arr_max = float(np.max(arr))
    return (arr - arr_min) / (arr_max - arr_min + 1e-8)


def _extract_shap_heatmap(shap_values, class_idx: int, num_classes: int) -> np.ndarray:
    """Extract a 2D SHAP heatmap robustly across SHAP output formats."""
    if isinstance(shap_values, list):
        if len(shap_values) == 0:
            raise ValueError("Empty SHAP values list returned.")

        # Common multi-class format: list[class] -> (batch, channels, height, width)
        selected_idx = min(class_idx, len(shap_values) - 1)
        arr = np.asarray(shap_values[selected_idx])
    else:
        arr = np.asarray(shap_values)

    # Remove leading batch dimension when present
    if arr.ndim >= 4 and arr.shape[0] == 1:
        arr = arr[0]

    # Handle arrays where class axis may be first or last
    if arr.ndim == 4:
        if arr.shape[-1] == num_classes:
            arr = arr[..., min(class_idx, arr.shape[-1] - 1)]
        elif arr.shape[0] == num_classes:
            arr = arr[min(class_idx, arr.shape[0] - 1)]

    # Reduce channel axis to produce 2D heatmap
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3):  # (C, H, W)
            heatmap = np.mean(np.abs(arr), axis=0)
        elif arr.shape[-1] in (1, 3):  # (H, W, C)
            heatmap = np.mean(np.abs(arr), axis=-1)
        else:
            # fallback: average over smallest axis
            heatmap = np.mean(np.abs(arr), axis=int(np.argmin(arr.shape)))
    elif arr.ndim == 2:
        heatmap = np.abs(arr)
    else:
        raise ValueError(f"Unsupported SHAP value shape after processing: {arr.shape}")

    return _normalize_map(heatmap)


def _build_shap_overlay(image_array: np.ndarray, heatmap_2d: np.ndarray) -> np.ndarray:
    """Create RGB overlay image from original image and normalized 2D heatmap."""
    h, w = image_array.shape[:2]
    if heatmap_2d.shape != (h, w):
        heatmap_2d = np.array(Image.fromarray((heatmap_2d * 255).astype(np.uint8)).resize((w, h))) / 255.0

    colored = (cm.get_cmap('RdYlBu_r')(heatmap_2d)[..., :3] * 255).astype(np.uint8)
    overlay = (0.6 * image_array.astype(np.float32) + 0.4 * colored.astype(np.float32)).clip(0, 255)
    return overlay.astype(np.uint8)

# File uploader - support multiple files
st.subheader("1. Upload MRI Slices")
uploaded_files = st.file_uploader(
    "Upload MRI slice(s) (.jpg, .jpeg, .png)", 
    type=['jpg', 'jpeg', 'png'], 
    accept_multiple_files=True
)

if uploaded_files is not None and len(uploaded_files) > 0:
    st.write(f"**Uploaded {len(uploaded_files)} file(s)**")
    
    # Display uploaded images in a grid
    cols = st.columns(min(len(uploaded_files), 4))
    for idx, uploaded_file in enumerate(uploaded_files[:4]):
        img = Image.open(uploaded_file).convert('RGB')
        with cols[idx % 4]:
            st.image(img, caption=f'Slice {idx+1}', use_column_width=True)
    
    if len(uploaded_files) > 4:
        st.write(f"... and {len(uploaded_files) - 4} more slices")

    # Analysis button
    if st.button("🔍 Analyze MRI Slices", type="primary"):
        start_time = time.time()
        
        # Store predictions for all slices
        all_predictions = []
        all_probabilities = []
        
        # Create progress bar
        progress_bar = st.progress(0)
        total_files = len(uploaded_files)
        
        # Process each uploaded file
        for idx, uploaded_file in enumerate(uploaded_files):
            image = Image.open(uploaded_file).convert('RGB')
            class_name, confidence, probs = predict_with_probs(image, model_path='model.pth')
            all_predictions.append((class_name, confidence))
            all_probabilities.append(probs)
            
            # Update progress bar
            progress = (idx + 1) / total_files
            progress_bar.progress(progress)
        
        # Calculate average probabilities across all slices (after processing all files)
        avg_probs = np.mean(all_probabilities, axis=0)
        predicted_idx = np.argmax(avg_probs)
        avg_confidence = avg_probs[predicted_idx]
        predicted_class = CLASS_NAMES[predicted_idx]
        
        inference_time = time.time() - start_time
        
        st.success(f"✅ Analysis complete in {inference_time:.3f} seconds")
        
        # Display results
        st.subheader("2. Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Predicted Class", DISPLAY_CLASS_NAMES[predicted_idx])
        
        with col2:
            st.metric("Confidence", f"{avg_confidence * 100:.2f}%")
        
        # Class Probability Bars
        st.subheader("3. Class Probabilities")
        
        # Create a horizontal bar chart using Streamlit
        prob_data = {DISPLAY_CLASS_NAMES[i]: float(avg_probs[i] * 100) for i in range(4)}
        
        # Display as metric bars
        for i, class_name in enumerate(DISPLAY_CLASS_NAMES):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.progress(float(avg_probs[i]))
            with col2:
                st.write(f"**{class_name}**: {float(avg_probs[i])*100:.1f}%")
        
        # Also show as bar chart
        st.bar_chart(prob_data)
        
        # SHAP Explanation
        st.subheader("4. SHAP Feature Importance")
        
        with st.spinner("Generating SHAP explanation..."):
            try:
                # Load model for SHAP
                model = ResNet18_4class()
                model.load_state_dict(torch.load('model.pth', map_location=torch.device('cpu')))
                model.eval()
                
                # Prepare image for SHAP
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                
                # Use first image for SHAP analysis
                first_image = Image.open(uploaded_files[0]).convert('RGB')
                input_tensor = transform(first_image).unsqueeze(0)
                
                # Create background dataset (using the input itself for faster computation)
                background = input_tensor
                
                # Use GradientExplainer for better results with fine-tuned models
                explainer = shap.GradientExplainer(model, background)
                shap_values = explainer.shap_values(input_tensor)
                
                # Build robust SHAP heatmap and overlay without matplotlib figure rendering
                img_array = np.array(first_image.resize((224, 224)))
                shap_heatmap = _extract_shap_heatmap(
                    shap_values=shap_values,
                    class_idx=predicted_idx,
                    num_classes=len(DISPLAY_CLASS_NAMES)
                )
                shap_overlay = _build_shap_overlay(img_array, shap_heatmap)

                col_a, col_b = st.columns(2)
                with col_a:
                    st.image(img_array, caption="Original MRI Slice", use_column_width=True)
                with col_b:
                    st.image(
                        shap_overlay,
                        caption=f"SHAP Explanation ({DISPLAY_CLASS_NAMES[predicted_idx]})",
                        use_column_width=True
                    )
                
                # Explain the SHAP result
                st.info(f"**SHAP Analysis:** The highlighted regions (red/yellow) indicate areas that most strongly influenced the model's prediction of **{DISPLAY_CLASS_NAMES[predicted_idx]}**.")
                
            except Exception as e:
                st.warning(f"SHAP analysis encountered an issue: {str(e)}")
                st.write("Showing feature importance based on class probabilities instead.")
                
                # Fallback: Avoid matplotlib rendering recursion issues
                sorted_indices = np.argsort(avg_probs)[::-1]
                st.caption("Class Probability Distribution")
                for i in sorted_indices:
                    label = DISPLAY_CLASS_NAMES[i]
                    value = float(avg_probs[i])
                    if i == predicted_idx:
                        st.markdown(f"**{label} (predicted): {value * 100:.1f}%**")
                    else:
                        st.markdown(f"{label}: {value * 100:.1f}%")
                    st.progress(value)
        
        # Patient Report Section
        st.subheader("5. Patient Report")
        
        # Generate report
        patient_id = st.text_input("Patient ID (optional)", value=f"PID_{int(time.time())}")
        
        report_text = f"""
================================================================================
                        ALZHEIMER'S DETECTION - MRI ANALYSIS REPORT
================================================================================

Patient ID: {patient_id}
Analysis Date: {time.strftime('%Y-%m-%d %H:%M:%S')}
Number of Slices Analyzed: {len(uploaded_files)}

--------------------------------------------------------------------------------
                              PREDICTION RESULTS
--------------------------------------------------------------------------------

Primary Diagnosis: {DISPLAY_CLASS_NAMES[predicted_idx]}
Confidence Level: {avg_confidence * 100:.2f}%

Class Probabilities:
  - Non-Demented:      {avg_probs[0]*100:6.2f}%
  - Very Mild Demented:{avg_probs[1]*100:6.2f}%
  - Mild Demented:     {avg_probs[2]*100:6.2f}%
  - Demented:          {avg_probs[3]*100:6.2f}%

Inference Time: {inference_time:.3f} seconds

--------------------------------------------------------------------------------
                                 INTERPRETATION
--------------------------------------------------------------------------------

The model has analyzed the uploaded MRI slice(s) and classified them as 
{DISPLAY_CLASS_NAMES[predicted_idx]} with a confidence of {avg_confidence*100:.2f}%.

This classification is based on subtle changes in brain structure visible 
in the MRI scan, particularly in regions associated with memory and cognitive 
function (such as the hippocampus).

*** IMPORTANT NOTICE ***
This is a computer-aided diagnosis tool and should NOT be used as the sole 
basis for medical decision-making. Please consult with a qualified healthcare 
professional for proper medical evaluation and diagnosis.

================================================================================
                              Technical Details
================================================================================

Model: ResNet18 (fine-tuned for 4-class classification)
Framework: PyTorch
Dataset: OASIS MRI Dataset

Report generated by Alzheimer's Detection Web App
================================================================================
"""
        
        st.text_area("Report Preview", report_text, height=300)
        
        # Download button for report
        st.download_button(
            label="📄 Download Patient Report",
            data=report_text,
            file_name=f"report_{patient_id}.txt",
            mime="text/plain"
        )
        
        # Additional information
        st.info("💡 **Tips for Better Results:**\n"
                "- Use high-quality MRI images with clear brain structures\n"
                "- Multiple slices from the same patient can improve accuracy\n"
                "- Consult with a radiologist for professional diagnosis")

else:
    # Show sample images or instructions when no file is uploaded
    st.info("👆 Please upload MRI slice(s) to begin analysis.")
    st.markdown("""
    ### Supported Classes:
    - Non-Demented
    - Very Mild Demented  
    - Mild Demented
    - Demented
    
    ### Features:
    - Multi-slice analysis support
    - Real-time SHAP explanations
    - Detailed probability distributions
    - Exportable patient reports
    """)
