# Dementia Detection Project - Enhancement TODO

## Current Status
- Basic Streamlit app with MRI upload, prediction, confidence, inference time, placeholder SHAP

## Enhancements to Implement

### Phase 1: Core Enhancements
- [x] 1. Modify `src/models.py` to return all class probabilities (Already implemented: predict_with_probs)
- [x] 2. Add Class Probability Bars in `demo/app.py` (Fixed syntax error)
- [x] 3. Add Inference Time + Progress Bar in `demo/app.py` (Added progress bar during inference)

### Phase 2: Additional Features
- [x] 4. Add Patient Report Section with download button (Already implemented)
- [x] 5. Add Multi-Slice Support (multiple file uploads) (Already implemented)

### Phase 3: Testing
- [ ] 6. Test the enhanced app

## Notes
- SHAP not in requirements.txt - skipped for now
- Using matplotlib/seaborn for visualizations
