# Pneumonia Detection from Chest X-Ray Images (E11)

A comprehensive machine learning system for pneumonia detection using radiomics features extracted from chest X-ray images. This project implements advanced feature engineering and compares multiple classification algorithms for medical diagnosis.

## 📊 Dataset

- **Source**: Chest X-ray images converted to radiomics features
- **Target**: Pneumonia diagnosis (0: Normal, 1: Pneumonia)
- **Features**: 100+ radiomics features including:
  - **Global intensity statistics**: Mean, standard deviation, entropy, skewness, kurtosis
  - **GLCM (Gray Level Co-occurrence Matrix)**: Texture descriptors (contrast, correlation, energy, homogeneity)
  - **FFT (Fast Fourier Transform)**: Frequency-domain features
  - **Edge metrics**: Edge count, density, strength
  - **LBP (Local Binary Pattern)**: Texture features
- **Split**: Train/Validation/Test sets with separate CSV files
- **Label Extraction**: Automatic from filename patterns (NORMAL2- = Normal, IM- = Pneumonia)

## 🎯 Objective

Develop an accurate pneumonia detection system using machine learning on radiomics features extracted from chest X-ray images, comparing multiple algorithms and feature engineering techniques.

## 🏗️ Project Structure

```
E11Pneumonia/
├── Code.py                          # Main analysis script
├── COMPLETION_SUMMARY.py            # Summary generation script
├── COMPLETION_SUMMARY.txt           # Generated completion summary
├── REPORT.md                        # Detailed project report
├── Visualizations.py                # Visualization scripts
├── dataset/                         # Feature datasets
│   ├── train_features.csv           # Training features
│   ├── val_features.csv             # Validation features
│   └── test_features.csv            # Test features
└── README.md                        # This file
```

## 🔧 Technologies Used

- **Libraries**: scikit-learn, pandas, numpy, matplotlib, seaborn
- **Python**: 3.7+
- **Feature Engineering**: PCA, feature selection, standardization
- **Medical Imaging**: Radiomics feature extraction from X-rays

## 📈 Models Implemented

1. **Logistic Regression** - Linear classifier with max_iter=1000
2. **Random Forest** - Ensemble with 100 estimators
3. **Gradient Boosting** - Boosting classifier with 100 estimators
4. **Support Vector Machine (SVM)** - RBF kernel with probability estimates

## 🔄 Workflow

### 1. Data Loading & Label Extraction
- Load train, validation, and test feature datasets
- Extract target labels from image filenames:
  - `NORMAL2-*` → 0 (Normal)
  - `IM-*` → 1 (Pneumonia)
- Display class distributions and ratios

### 2. Exploratory Data Analysis (EDA)
- Analyze feature distributions and correlations
- Check for missing values and data quality
- Understand radiomics feature characteristics

### 3. Feature Engineering & Preprocessing
- **Standardization**: StandardScaler for zero mean, unit variance
- **Dimensionality Reduction**: PCA analysis to determine optimal components
  - Calculate components needed for 90% and 95% variance retention
  - Apply PCA transformation to reduce feature space
- **Feature Selection**: SelectKBest with f_classif to select top 15 features
- Compare three feature configurations:
  - Original Features (all features)
  - Selected Features (top 15)
  - PCA Reduced (optimal components)

### 4. Model Training & Cross-Validation
- Train all 4 models on each feature configuration
- 5-fold cross-validation for robust evaluation
- Hyperparameter tuning using GridSearchCV for SVM
- Evaluate on validation set to prevent overfitting

### 5. Model Evaluation & Comparison
For each model and configuration:
- **Accuracy**: Overall correctness
- **Precision**: Positive predictive value (correct pneumonia predictions)
- **Recall**: Sensitivity (correctly identified pneumonia cases)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Detailed prediction breakdown
- **Clinical Metrics**: Sensitivity and specificity

### 6. Feature Importance Analysis
- For tree-based models (Random Forest, Gradient Boosting):
  - Extract feature importances
  - Rank top 15 most important radiomics features
  - Understand which features contribute most to pneumonia detection

### 7. Results Summary & Deployment Readiness
- Compare all model configurations
- Identify best performing model
- Generate completion summary
- Assess clinical relevance (sensitivity, specificity)

## 📊 Expected Output

### Console Output
- Dataset shapes and class distributions
- PCA analysis results (components for variance retention)
- Top 15 selected features with f-scores
- Cross-validation results for all models
- Test set performance metrics
- Feature importance rankings
- Final summary with best model identification

### Generated Files
- **COMPLETION_SUMMARY.txt** - Detailed project completion report
- **Model comparison tables** - Performance metrics across all configurations

### Visualizations (via Visualizations.py)
- Feature distributions and correlations
- ROC curves for model comparison
- Confusion matrices
- Feature importance plots
- Performance comparison charts

## 🚀 Running the Project

```bash
# Navigate to the project directory
cd "E11Pneumonia"

# Ensure virtual environment is activated
# On Windows PowerShell:
..\..\\.venv\Scripts\Activate.ps1

# Run the main analysis
python Code.py

# Generate visualizations (if available)
python Visualizations.py

# Generate completion summary
python COMPLETION_SUMMARY.py
```

## 🔑 Key Features

- **Medical Imaging Focus**: Uses radiomics features from chest X-rays
- **Comprehensive Feature Engineering**: PCA, feature selection, standardization
- **Multi-Configuration Comparison**: Original, selected, and PCA features
- **Clinical Relevance**: Includes sensitivity and specificity metrics
- **Cross-Validation**: 5-fold CV for robust model evaluation
- **Hyperparameter Tuning**: GridSearchCV for optimal SVM parameters
- **Feature Importance**: Understands which radiomics features matter most
- **Deployment Ready**: Identifies best model for clinical use

## 💡 Radiomics Feature Categories

### Global Intensity Statistics
- Mean, standard deviation, entropy
- Skewness, kurtosis, range
- Basic image intensity characteristics

### GLCM Texture Features
- Contrast, correlation, energy, homogeneity
- Texture patterns in the image
- Spatial relationships between pixels

### FFT Frequency Features
- Frequency-domain analysis
- High/low frequency components
- Spectral characteristics of the image

### Edge Metrics
- Edge count and density
- Edge strength measurements
- Boundary detection features

### LBP Features
- Local texture patterns
- Binary pattern descriptors
- Micro-texture analysis

## 🔍 Analysis Tips

1. **Check class balance** - Pneumonia detection often has imbalanced classes
2. **Review clinical metrics** - Focus on sensitivity (recall) for medical diagnosis
3. **Compare feature configurations** - See if feature selection or PCA improves performance
4. **Analyze feature importance** - Understand which radiomics features are most diagnostic
5. **Evaluate ROC-AUC** - Important for imbalanced medical datasets
6. **Check cross-validation stability** - Ensure consistent performance across folds

## 📋 Expected Results

- **Accuracy**: Typically 85-95% depending on feature quality
- **Sensitivity (Recall)**: Critical for pneumonia detection (>90% preferred)
- **Specificity**: Should also be high to avoid false positives
- **Best Model**: Often Random Forest or Gradient Boosting for this task
- **Feature Reduction**: PCA and feature selection should maintain or improve performance
- **Clinical Readiness**: Model should achieve acceptable sensitivity/specificity

## 🏥 Medical Context

### Why Radiomics for Pneumonia?
- Chest X-rays are standard diagnostic tool
- Radiomics extracts quantitative features from images
- Machine learning can identify subtle patterns
- Automated diagnosis can assist radiologists

### Clinical Importance
- **Sensitivity**: Ability to detect pneumonia when present (avoid false negatives)
- **Specificity**: Ability to correctly identify normal cases (avoid false positives)
- **F1-Score**: Balances precision and recall for overall diagnostic accuracy

### Deployment Considerations
- Model should be validated on external datasets
- Clinical trials required for medical use
- Integration with existing radiology workflows
- Explainability important for medical acceptance

## ✅ Success Criteria

- All datasets load successfully with proper label extraction
- Feature engineering completes without errors
- All 4 models train on 3 different configurations
- Cross-validation provides stable performance estimates
- Test set evaluation shows reasonable accuracy (>80%)
- Clinical metrics (sensitivity, specificity) are acceptable
- Feature importance analysis identifies key radiomics features
- Completion summary is generated
- Best model is identified for potential deployment
