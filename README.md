# SuperEnsemble-Hierarchial-Prediction

A framework for hierarchical classification using super-ensembles of diverse machine learning models. The system trains level-wise classifiers, stacks multiple ensemble methods, and applies a meta-learner to boost predictive performance. Post-processing ensures hierarchical consistency, making it robust for multi-level label prediction tasks.

## Features
* Handles hierarchical labels with parent-child dependencies
* Combines multiple ensemble families (Random Forest, XGBoost, LightGBM, CatBoost, etc.) into a super-ensemble
* Uses stacking with a meta-learner for final predictions
* Includes strong data cleaning and preprocessing pipeline
* Ensures hierarchical consistency in predictions

## Data Cleaning
The dataset underwent extensive cleaning before model building:

1. Missing value handling

   * Dropped rows with missing targets
   * Imputed numeric features using mean or median
   * Imputed categorical features using mode or most frequent values

2. Numeric feature transformations

   * Reduced skewness using log, square-root, Box-Cox, or Yeo-Johnson transformations
   * Stabilized variance across features
   * Compressed heavy tails before outlier capping and scaling

3. Outlier treatment

   * Detected outliers using IQR or Z-score
   * Applied capping or winsorization after transformations

4. Duplicates and inconsistencies

   * Removed duplicate rows
   * Standardized inconsistent category names

5. Noise reduction

   * Removed rows with excessive missingness
   * Filtered irrelevant samples outside the label hierarchy

## Preprocessing
* Encoded categorical variables using Label Encoding or One-Hot Encoding
* Scaled numeric features using StandardScaler, MinMaxScaler, or RobustScaler
* Cleaned textual features (if present) with lowercasing, stopword removal, TF-IDF or embeddings
* Built parent-child mappings for hierarchical labels
* Performed stratified train-test split preserving hierarchical label distribution

## Model Building

1. Base learners
   * Logistic Regression, Random Forest, XGBoost, LightGBM
     
2. Level-wise training
   * Separate models trained for each hierarchy level
   * Conditional training so deeper levels are only trained if parent prediction is correct

3. Super-ensemble stacking
   * Combined predictions from base learners
   * Meta-learner (Logistic Regression for final prediction)


