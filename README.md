# Diabetes Prediction

Data cleaning and classification on a diabetes dataset (100,000 rows, 9 columns).

Dataset source: [Diabetes prediction dataset on Kaggle](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)

## Workflow
1. `corruption_code.ipynb`: deliberately adds missing values, inconsistent labels and typos to `diabetes_prediction_dataset.csv`, producing `dataset_after_modifications.csv`.
2. `dataset_cleaned_MLmodel.ipynb`: cleaning, exploration, encoding, train/test split (80/20, stratified), imputation and scaling fitted on training data, then three models.

## Results (test set, diabetic class)
| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.958 | 0.85 | 0.64 | 0.73 | 0.96 |
| Decision Tree (balanced) | 0.951 | 0.72 | 0.73 | 0.73 | 0.85 |
| SVM, RBF (balanced) | 0.883 | 0.43 | 0.92 | 0.58 | 0.97 |

Only about 9% of records are diabetic, so accuracy alone is misleading. SVM finds the most diabetic cases but raises many false alarms. SVM was selected for its high recall on diabetic cases.

## Run
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn jupyter
jupyter notebook
```
Run `dataset_cleaned_MLmodel.ipynb` from the project folder. The corruption notebook samples randomly, so re-running it changes the modified dataset and the results.
