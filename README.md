# Red Wine Quality Classification

A team machine learning course project comparing neural networks,
support vector machines, and random forests for red wine quality classification.

**Course:** ESE 4170, Washington University in St. Louis  
**Team:** Ethan Yan, Tongyang (Jason) Wang, and Rita Wang  
**Completed:** December 2025

## Overview

This project examines how preprocessing, feature selection, and model choice
affect classification of wine quality from physicochemical measurements.

We compare three supervised learning approaches under two target formulations:
- Six-class classification using the original quality scores
- Binary classification grouping scores into low and high quality

## My Contributions — Tongyang (Jason) Wang

- Implemented data preprocessing, including IQR-based outlier detection
  and removal.
- Designed the model-based feature selection approach used in the experiments.
- Developed and tuned Random Forest classifiers for both six-class
  and binary classification.
- Analyzed Random Forest performance, including confusion matrices,
  class-level metrics, and the effects of feature selection.
- Contributed the preprocessing and Random Forest methods and results
  to the final group report.

The neural network and SVM components were developed by my teammates.

## Dataset

The project uses the red wine subset of the
[UCI Wine Quality dataset](https://archive.ics.uci.edu/dataset/186/wine+quality).

The original dataset contains:
- 1,599 samples of Portuguese Vinho Verde red wine
- 11 physicochemical input features
- Quality scores ranging from 3 to 8
- No missing values

For binary classification, the notebook defines:
- Low quality: scores ≤ 5
- High quality: scores ≥ 6

The notebook's label mapping is authoritative; the report contains a
typographical inconsistency in its description of this threshold.

## Methods

### Data Preparation
- Exploratory analysis of feature distributions and class imbalance
- IQR-based outlier removal
- Stratified train/test splitting

### Models
- Artificial neural network using scikit-learn's MLPClassifier
- Support vector machine with linear and RBF kernels
- Random Forest classifier

### Model Selection and Evaluation
- Comparison of StandardScaler, MinMaxScaler, and RobustScaler
- Model-based feature selection
- Hyperparameter tuning using GridSearchCV
- Evaluation using accuracy, precision, recall, F1, and confusion matrices

## Selected Results

Test accuracies reported for models with feature selection:

| Model | Six-class accuracy | Binary accuracy |
|---|---:|---:|
| Neural network (MLP) | 59.41% | 74.48% |
| Support vector machine | 62.76% | 76.99% |
| Random Forest | 72.38% | 82.43% |

Random Forest achieved the highest reported test accuracy in both settings.
Feature selection had mixed effects across models, while the binary
formulation simplified the prediction task.

Six-class and binary accuracies measure different tasks and should not
be interpreted as directly comparable improvements on the same target.

## Repository Contents

- `final_project.ipynb`: Data exploration, preprocessing, model training,
  tuning, and evaluation
- `final_project_report_Ethan_Jason_Rita.pdf`: Final group report

## Running the Notebook

1. Download the red wine dataset from the UCI repository.
2. Place `winequality-red.csv` at:
   `wine+quality/winequality-red.csv`
   or update the loading path in the notebook.
3. Install the dependencies:

   pip install numpy pandas matplotlib seaborn scikit-learn ydata-profiling

4. Open `final_project.ipynb` in Jupyter or Google Colab and run
   the cells sequentially.

The dataset is not included in this repository.

## Limitations

This repository preserves the original course-project implementation.

- Results are based on single train/test splits; the Random Forest
  experiments use a different random seed from the MLP and SVM experiments.
- Outlier thresholds are computed before the train/test split, and supervised
  feature selection is performed before the inner cross-validation search.
  A stricter evaluation would fit these steps within each training fold.
- Rare quality scores are difficult to predict, so overall accuracy should
  be considered alongside class-level metrics.