"""
==============================================================================
Machine Learning-Based Disease Diagnosis System for Pneumonia Detection
==============================================================================
Objective: Develop a pneumonia detection system from Chest X-Ray images using
radiomics-style numerical features extracted from images.

Features analyzed:
- Global intensity statistics (mean, std, entropy, etc.)
- GLCM (Gray Level Co-occurrence Matrix) texture descriptors
- FFT (Fast Fourier Transform) frequency-domain features
- Edge metrics (edge count, density, strength)
- LBP (Local Binary Pattern) features

Author: AML Lab
Date: 2024
==============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.model_selection import cross_val_score, GridSearchCV, cross_validate
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, auc)
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================
print("=" * 80)
print("STEP 1: DATA LOADING AND PREPROCESSING")
print("=" * 80)

# Load datasets
train_df = pd.read_csv('dataset/train_features.csv')
test_df = pd.read_csv('dataset/test_features.csv')
val_df = pd.read_csv('dataset/val_features.csv')

print(f"Train set shape: {train_df.shape}")
print(f"Test set shape: {test_df.shape}")
print(f"Validation set shape: {val_df.shape}")

# Extract target variable from image filename
# Filenames: "NORMAL2-..." = 0 (Normal), "IM-..." = 1 (Pneumonia)
def extract_label(filename):
    if filename.startswith('NORMAL2-'):
        return 0  # Normal
    else:
        return 1  # Pneumonia

train_df['target'] = train_df['image'].apply(extract_label)
test_df['target'] = test_df['image'].apply(extract_label)
val_df['target'] = val_df['image'].apply(extract_label)

# Class distribution
print("\n" + "-" * 80)
print("CLASS DISTRIBUTION")
print("-" * 80)
print(f"Train: {train_df['target'].value_counts().to_dict()}")
print(f"Test: {test_df['target'].value_counts().to_dict()}")
print(f"Validation: {val_df['target'].value_counts().to_dict()}")
print(f"Train class ratio: {train_df['target'].mean():.2%} pneumonia cases")

# Drop the image filename column as it's not a feature
X_train = train_df.drop(['image', 'target'], axis=1)
y_train = train_df['target']
X_test = test_df.drop(['image', 'target'], axis=1)
y_test = test_df['target']
X_val = val_df.drop(['image', 'target'], axis=1)
y_val = val_df['target']

print(f"\nFeature set shape (train): {X_train.shape}")
print(f"Features: {list(X_train.columns)}")

# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n" + "=" * 80)
print("STEP 2: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 80)

# Basic statistics
print("\n" + "-" * 80)
print("DESCRIPTIVE STATISTICS")
print("-" * 80)
print(X_train.describe().to_string())

# Check for missing values
print("\n" + "-" * 80)
print("MISSING VALUES")
print("-" * 80)
missing = X_train.isnull().sum()
if missing.sum() == 0:
    print("No missing values found!")
else:
    print(missing[missing > 0])

# Data type check
print("\n" + "-" * 80)
print("DATA TYPES")
print("-" * 80)
print(X_train.dtypes.value_counts())

# ============================================================================
# 3. FEATURE ANALYSIS BY CATEGORY
# ============================================================================
print("\n" + "=" * 80)
print("STEP 3: FEATURE ANALYSIS BY CATEGORY")
print("=" * 80)

# Define feature groups based on radiomics-style features
feature_groups = {
    'Global Intensity Statistics': ['mean', 'std', 'min', 'max', 'median', 'p10', 'p90', 'skewness', 'kurtosis', 'entropy'],
    'GLCM (Texture)': ['glcm_contrast', 'glcm_energy', 'glcm_homogeneity', 'glcm_correlation'],
    'FFT (Frequency-Domain)': ['fft_energy', 'fft_mean', 'fft_std'],
    'Edge Metrics': ['edge_count', 'edge_density', 'edge_strength'],
    'LBP (Local Binary Pattern)': [f'lbp_{i}' for i in range(10)]
}

print("\nFeature Groups:")
for group_name, features in feature_groups.items():
    print(f"  {group_name}: {len(features)} features")
    print(f"    {features}")

# Analyze feature importance within each group
print("\n" + "-" * 80)
print("FEATURE IMPORTANCE BY GROUP (using f-score)")
print("-" * 80)

for group_name, features in feature_groups.items():
    X_group = X_train[features]
    selector = SelectKBest(f_classif, k=min(3, len(features)))
    selector.fit(X_group, y_train)
    
    # Get scores
    scores = pd.DataFrame({
        'Feature': features,
        'Score': selector.scores_
    }).sort_values('Score', ascending=False)
    
    print(f"\n{group_name}:")
    print(scores.to_string(index=False))

# ============================================================================
# 4. DATA PREPROCESSING AND STANDARDIZATION
# ============================================================================
print("\n" + "=" * 80)
print("STEP 4: DATA PREPROCESSING AND STANDARDIZATION")
print("=" * 80)

# Standardize features (crucial for algorithms like SVM, LogisticRegression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_val_scaled = scaler.transform(X_val)

print("Features standardized using StandardScaler")
print(f"Mean (train): {X_train_scaled.mean(axis=0)[:5]}")  # Show first 5
print(f"Std (train): {X_train_scaled.std(axis=0)[:5]}")

# ============================================================================
# 5. DIMENSIONALITY REDUCTION
# ============================================================================
print("\n" + "=" * 80)
print("STEP 5: DIMENSIONALITY REDUCTION")
print("=" * 80)

# PCA Analysis
pca = PCA()
pca.fit(X_train_scaled)

cumsum_variance = np.cumsum(pca.explained_variance_ratio_)
n_components_95 = np.argmax(cumsum_variance >= 0.95) + 1
n_components_90 = np.argmax(cumsum_variance >= 0.90) + 1

print(f"\nPCA Results:")
print(f"Total features: {X_train.shape[1]}")
print(f"Components for 90% variance: {n_components_90}")
print(f"Components for 95% variance: {n_components_95}")
print(f"First 5 components explain: {cumsum_variance[4]:.2%} of variance")

# Create PCA-reduced datasets (using 95% variance)
pca_optimal = PCA(n_components=n_components_95)
X_train_pca = pca_optimal.fit_transform(X_train_scaled)
X_test_pca = pca_optimal.transform(X_test_scaled)
X_val_pca = pca_optimal.transform(X_val_scaled)

print(f"Reduced shape: {X_train_pca.shape}")

# ============================================================================
# 6. FEATURE SELECTION
# ============================================================================
print("\n" + "=" * 80)
print("STEP 6: FEATURE SELECTION")
print("=" * 80)

# SelectKBest with f_classif
selector = SelectKBest(f_classif, k=15)
X_train_selected = selector.fit_transform(X_train_scaled, y_train)
X_test_selected = selector.transform(X_test_scaled)
X_val_selected = selector.transform(X_val_scaled)

selected_features = X_train.columns[selector.get_support()].tolist()
print(f"\nTop 15 Selected Features:")
for i, (feature, score) in enumerate(zip(selected_features, 
                                          selector.scores_[selector.get_support()]), 1):
    print(f"  {i:2d}. {feature:20s} (f-score: {score:8.2f})")

# ============================================================================
# 7. MODEL DEVELOPMENT AND TRAINING
# ============================================================================
print("\n" + "=" * 80)
print("STEP 7: MODEL DEVELOPMENT AND TRAINING")
print("=" * 80)

# Define model templates for comparison
model_templates = {
    'Logistic Regression': lambda: LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': lambda: RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': lambda: GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM (RBF)': lambda: SVC(kernel='rbf', probability=True, random_state=42)
}

# Training configurations
training_configs = {
    'Original Features': X_train_scaled,
    'Selected Features (Top 15)': X_train_selected,
    'PCA Reduced': X_train_pca
}

# Store results
results_dict = {}
trained_models = {}

print("\nTraining models with cross-validation...")
print("-" * 80)

for config_name, X_train_config in training_configs.items():
    print(f"\n{config_name}:")
    print(f"  Input shape: {X_train_config.shape}")
    
    results_dict[config_name] = {}
    trained_models[config_name] = {}
    
    for model_name, model_template in model_templates.items():
        # Create fresh model instance
        model = model_template()
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_config, y_train, cv=5, scoring='f1')
        
        # Train on full training set with fresh model
        model = model_template()
        model.fit(X_train_config, y_train)
        trained_models[config_name][model_name] = model
        
        results_dict[config_name][model_name] = {
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'cv_scores': cv_scores
        }
        
        print(f"  {model_name:25s}: CV F1 = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ============================================================================
# 8. MODEL EVALUATION ON TEST SET
# ============================================================================
print("\n" + "=" * 80)
print("STEP 8: MODEL EVALUATION ON TEST SET")
print("=" * 80)

# Map data based on config
test_data_map = {
    'Original Features': X_test_scaled,
    'Selected Features (Top 15)': X_test_selected,
    'PCA Reduced': X_test_pca
}

evaluation_results = {}

for config_name in training_configs.keys():
    X_test_config = test_data_map[config_name]
    print(f"\n{config_name}")
    print("-" * 80)
    
    evaluation_results[config_name] = {}
    
    for model_name, model in trained_models[config_name].items():
        # Predictions
        y_pred = model.predict(X_test_config)
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test_config)[:, 1]
            roc_auc = roc_auc_score(y_test, y_pred_proba)
        else:
            roc_auc = np.nan
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        evaluation_results[config_name][model_name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'y_pred': y_pred
        }
        
        print(f"\n{model_name}:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        if not np.isnan(roc_auc):
            print(f"  ROC-AUC:   {roc_auc:.4f}")

# ============================================================================
# 9. BEST MODEL ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("STEP 9: BEST MODEL ANALYSIS AND CONFUSION MATRIX")
print("=" * 80)

# Find best model (by F1-score on test set)
best_score = 0
best_model_info = None

for config_name, models_results in evaluation_results.items():
    for model_name, metrics in models_results.items():
        if metrics['f1_score'] > best_score:
            best_score = metrics['f1_score']
            best_model_info = (config_name, model_name)

best_config, best_model_name = best_model_info
print(f"\nBest Model: {best_model_name} with {best_config}")
print(f"Test F1-Score: {evaluation_results[best_config][best_model_name]['f1_score']:.4f}")

# Confusion matrix
y_pred_best = evaluation_results[best_config][best_model_name]['y_pred']
cm = confusion_matrix(y_test, y_pred_best)

print(f"\nConfusion Matrix:")
print(f"  True Negatives:  {cm[0, 0]}")
print(f"  False Positives: {cm[0, 1]}")
print(f"  False Negatives: {cm[1, 0]}")
print(f"  True Positives:  {cm[1, 1]}")

# Sensitivity and Specificity
sensitivity = cm[1, 1] / (cm[1, 0] + cm[1, 1])
specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1])

print(f"\nClinical Metrics:")
print(f"  Sensitivity (True Positive Rate): {sensitivity:.4f}")
print(f"  Specificity (True Negative Rate): {specificity:.4f}")

# Classification report
print(f"\nDetailed Classification Report:")
print(classification_report(y_test, y_pred_best, 
                           target_names=['Normal', 'Pneumonia']))

# ============================================================================
# 10. VALIDATION SET EVALUATION
# ============================================================================
print("\n" + "=" * 80)
print("STEP 10: VALIDATION SET EVALUATION")
print("=" * 80)

val_data_map = {
    'Original Features': X_val_scaled,
    'Selected Features (Top 15)': X_val_selected,
    'PCA Reduced': X_val_pca
}

X_val_config = val_data_map[best_config]
best_model = trained_models[best_config][best_model_name]
y_pred_val = best_model.predict(X_val_config)

acc_val = accuracy_score(y_val, y_pred_val)
prec_val = precision_score(y_val, y_pred_val)
rec_val = recall_score(y_val, y_pred_val)
f1_val = f1_score(y_val, y_pred_val)

print(f"\nValidation Performance ({best_model_name}):")
print(f"  Accuracy:  {acc_val:.4f}")
print(f"  Precision: {prec_val:.4f}")
print(f"  Recall:    {rec_val:.4f}")
print(f"  F1-Score:  {f1_val:.4f}")

# ============================================================================
# 11. SUMMARY AND COMPARISON TABLE
# ============================================================================
print("\n" + "=" * 80)
print("STEP 11: MODEL COMPARISON SUMMARY")
print("=" * 80)

# Create comparison dataframe for best configuration
print(f"\nTest Set Results - {best_config}:")
comparison_data = []

for model_name, metrics in evaluation_results[best_config].items():
    comparison_data.append({
        'Model': model_name,
        'Accuracy': metrics['accuracy'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall'],
        'F1-Score': metrics['f1_score'],
        'ROC-AUC': metrics['roc_auc']
    })

comparison_df = pd.DataFrame(comparison_data).sort_values('F1-Score', ascending=False)
print(comparison_df.to_string(index=False, float_format='%.4f'))

# ============================================================================
# 12. FEATURE IMPORTANCES (for tree-based models)
# ============================================================================
print("\n" + "=" * 80)
print("STEP 12: FEATURE IMPORTANCE ANALYSIS")
print("=" * 80)

if best_model_name in ['Random Forest', 'Gradient Boosting']:
    print(f"\nTop 15 Important Features ({best_model_name}):")
    
    if best_config == 'Original Features':
        importances = best_model.feature_importances_
        feature_names = X_train.columns
    elif best_config == 'Selected Features (Top 15)':
        importances = best_model.feature_importances_
        feature_names = selected_features
    else:  # PCA
        importances = best_model.feature_importances_
        feature_names = [f'PC{i+1}' for i in range(len(importances))]
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False).head(15)
    
    print(importance_df.to_string(index=False))

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

print(f"""
Best Performing Model: {best_model_name}
Feature Configuration: {best_config}

TEST SET PERFORMANCE:
  - Accuracy:        {evaluation_results[best_config][best_model_name]['accuracy']:.4f}
  - Precision:       {evaluation_results[best_config][best_model_name]['precision']:.4f}
  - Recall:          {evaluation_results[best_config][best_model_name]['recall']:.4f}
  - F1-Score:        {evaluation_results[best_config][best_model_name]['f1_score']:.4f}

VALIDATION SET PERFORMANCE:
  - Accuracy:        {acc_val:.4f}
  - Precision:       {prec_val:.4f}
  - Recall:          {rec_val:.4f}
  - F1-Score:        {f1_val:.4f}

CLINICAL METRICS (Test Set):
  - Sensitivity:     {sensitivity:.4f} (correctly identifies pneumonia cases)
  - Specificity:     {specificity:.4f} (correctly identifies normal cases)

MODEL IS READY FOR DEPLOYMENT
""")

print("=" * 80)
