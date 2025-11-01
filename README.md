# 📡 Project: Feature Engineering for Customer Churn Prediction

### Project Overview

This project demonstrates an end-to-end machine learning workflow to predict customer churn for a telecommunications company. The primary objective is to **quantify the impact of feature engineering** by building, comparing, and analyzing three distinct models:

1.  **Baseline Model:** Trained on raw, cleaned data.
2.  **Enhanced Model:** Trained on a dataset enriched with newly engineered features.
3.  **Selected Features Model:** Trained on a refined subset of features identified by an embedded selection method.

This repository showcases advanced data preprocessing, the creation of interaction and behavioral features, and the use of robust `scikit-learn` pipelines to ensure a reproducible and fair model comparison.

### Dataset

The analysis uses the **WA_Fn-UseC_-Telco-Customer-Churn.csv** dataset, which contains 7,043 customer records and 21 columns. The target variable is `Churn`, indicating whether a customer left the service.

A key data quality challenge was identified and resolved:
* The `TotalCharges` column was incorrectly typed as `object` due to 11 missing values (represented as empty strings).
* These were successfully converted to numeric, and the `NaN` values were imputed using the dataset's **median** to preserve the distribution.

---

### Methodology

A systematic, multi-stage approach was taken to measure the impact of feature engineering.

#### 1. Data Cleaning & Preparation
* `TotalCharges`: Converted to numeric, 11 missing values imputed with the `median`.
* `Churn`: Target variable mapped from 'Yes'/'No' to a binary `1`/`0` format.
* `customerID`: Dropped as it is a non-predictive identifier.

#### 2. Model 1: The Baseline
To establish a performance benchmark, a baseline `LogisticRegression` model was built.
* **Preprocessing:** A `ColumnTransformer` pipeline was used to apply `StandardScaler` to numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`) and `OneHotEncoder` to all categorical features.
* **Data Split:** The data was split (80% train, 20% test) with `stratify=y` to ensure the imbalanced churn class was represented equally in both sets.

#### 3. Feature Engineering
A new, enriched dataset (`df_eng`) was created by adding four new features based on domain knowledge:
* **`tenure_group` (Binning):** The continuous `tenure` feature was binned into five distinct groups ('0-1 Year', '1-2 Years', '2-4 Years', '4-5 Years', '5+ Years') to capture non-linear relationships.
* **Category Simplification:** Binary service features (e.g., `OnlineSecurity`, `TechSupport`) were simplified by replacing 'No internet service' with 'No', creating a consistent binary 'Yes'/'No' format.
* **`num_add_services` (Aggregation):** A new feature was created by summing the total number of 'Yes' responses across six add-on services (e.g., `OnlineBackup`, `DeviceProtection`, `StreamingTV`). This feature acts as a proxy for customer engagement.
* **`monthly_charge_ratio` (Interaction):** A ratio was calculated as `MonthlyCharges / (tenure + 1)` to model the "value-for-loyalty" of a customer.

#### 4. Model 2: The Enhanced Model
An identical `LogisticRegression` model was trained on the new dataset containing the engineered features. The original `tenure` feature was dropped in favor of the binned `tenure_group`.

#### 5. Model 3: The Selected Features Model
To test if a simpler model could be more effective, a third model was built using feature selection.
* **Method:** `SelectFromModel`, an embedded method, was used with a `RandomForestClassifier` as the estimator.
* **Threshold:** The selector was configured to automatically keep all features with an importance score greater than the `median` importance.
* The resulting subset of features was then used to train the final `LogisticRegression` model.

---

### Results & Model Comparison

Performance was evaluated using **Accuracy** (for overall correctness) and **F1-Score for the Churn Class** (a robust metric for the imbalanced positive class).

| Model | Accuracy | F1-Score (Class 1: Churn) |
| :--- | :---: | :---: |
| **Model 1: Baseline** | 0.80 | **0.60** |
| **Model 2: Enhanced (Eng. Features)**| **0.81** | 0.59 |
| **Model 3: Selected Features** | **0.81** | 0.59 |

#### Analysis of Findings

* **Impact of Feature Engineering:** The engineered features provided a minor lift in **overall accuracy** (80% to 81%). However, they did not improve (and in fact, slightly decreased) the model's ability to predict the minority churn class, as seen by the F1-score.
* **Impact of Feature Selection:** The feature selection step successfully reduced the model's complexity without any loss in performance, matching the enhanced model's accuracy and F1-score.
* **Conclusion:** This demonstrates a critical data science concept: feature engineering is an iterative process. While these specific features were intuitive, they did not add new predictive information for the `LogisticRegression` model, suggesting the original features (like `Contract` and `TotalCharges`) already captured the primary signal for churn.

---

### 💡 Feature Importance

To understand the key drivers of churn in the enhanced model, a `RandomForestClassifier` was used to extract feature importances. The analysis revealed that newly engineered features were highly influential.

**Top Predictive Features:**
1.  **`Contract_Month-to-month`** (One-hot encoded)
2.  **`TotalCharges`** (Original)
3.  **`monthly_charge_ratio`** (Engineered)
4.  **`InternetService_Fiber optic`** (One-hot encoded)
5.  **`tenure_group_0-1 Year`** (Engineered)

This confirms that contract type and total spending are top predictors, but our engineered `monthly_charge_ratio` and `tenure_group` features also proved to be highly relevant signals for the model.

### Technical Stack

* **Data Manipulation:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning (Scikit-learn):**
    * **Preprocessing:** `StandardScaler`, `OneHotEncoder`
    * **Workflow:** `Pipeline`, `ColumnTransformer`
    * **Modeling:** `LogisticRegression`, `RandomForestClassifier`
    * **Feature Selection:** `SelectFromModel`
    * **Evaluation:** `train_test_split`, `classification_report`, `accuracy_score`
