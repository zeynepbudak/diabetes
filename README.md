# Diabetes Prediction with Feature Engineering

Predicting whether a woman has diabetes from routine health measurements, and testing whether new clinical features improve the model.

## Problem

The goal is a machine learning model that predicts diabetes, built after careful data analysis and feature engineering.

## Data

The [Pima Indians Diabetes](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) dataset from the US National Institute of Diabetes and Digestive and Kidney Diseases. It describes **768 women** aged 21 or older from the Pima Indian community near Phoenix, Arizona. **34.9%** have diabetes.

| Column | Description |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Plasma glucose 2 hours after an oral glucose tolerance test |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skinfold thickness (mm) |
| `Insulin` | 2-hour serum insulin (μU/ml) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes risk based on family history |
| `Age` | Age in years |
| `Outcome` | Diabetes (1) or not (0) |

## Exploratory findings

- **Hidden missing values:** glucose, blood pressure, skin thickness, insulin and BMI cannot be 0, so zeros mean "not measured". Insulin is missing for 374 women (49%) and skin thickness for 227 (30%).
- Women with diabetes have clearly higher **glucose** (142 vs 111 on average), BMI, age and number of pregnancies.

## Method

1. Zeros in the five measurements above are recoded as missing.
2. **Feature engineering** with standard medical cut-offs: WHO BMI categories, glucose categories (prediabetes 140–199), normal insulin range, age group and interactions such as glucose × pregnancies. Two flags mark whether insulin or skin thickness was measured.
3. **Train–test split:** 75% training, 25% test, stratified by outcome.
4. **Preprocessing inside the model pipeline**, learned on the training data only: median imputation, outlier capping and standardisation.
5. **Models:** logistic regression and random forest, each with the **original** and with the **extended** feature set, compared with 5-fold cross-validation and evaluated once on the test set.

## Results

Test set (192 women):

| Model | Features | ROC AUC | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Logistic regression | original | 0.824 | 0.729 | 0.636 | 0.522 | 0.574 |
| Logistic regression | with new features | 0.830 | 0.729 | 0.636 | 0.522 | 0.574 |
| Random forest | original | 0.810 | 0.755 | 0.672 | 0.582 | 0.624 |
| Random forest | with new features | 0.813 | 0.734 | 0.638 | 0.552 | 0.592 |

**Takeaways**

- The new features **do not clearly improve** the models. In cross-validation, the original features were even slightly better (ROC AUC 0.83 vs 0.82). The test differences are within the noise of a 192-person test set. The original measurements already contain most of the information.
- **Glucose** is by far the most important predictor, followed by glucose × pregnancies, BMI and age:

<img src="images/feature_importance.png" width="480" alt="Feature importance of the random forest">

- The models find only about half of the women with diabetes (recall 0.52–0.58). For screening, a lower probability threshold would catch more cases, at the cost of more false positives.

## How to run

```bash
pip install -r requirements.txt
python diabetes_prediction.py --data data/diabetes.csv          # models only
python diabetes_prediction.py --data data/diabetes.csv --eda    # with exploratory analysis
```

## Tech stack

Python, pandas, scikit-learn, matplotlib
