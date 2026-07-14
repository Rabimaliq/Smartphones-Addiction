# 📱 Smartphone Screen Addiction Predictor

An end-to-end Machine Learning web application that predicts user screen addiction risk based on daily digital habits, demographic data, and lifestyle factors. The project features a predictive backend powered by a **Random Forest Classifier** and an interactive user interface built with **Streamlit**.

---

**Live App Link:** [(https://smartphones-addiction.streamlit.app/]

## 📊 Model Performance & Metrics

The model was trained on 5,625 samples and validated on an independent test set of 1,875 samples. It achieved a high classification accuracy and strong predictive power, particularly in identifying high-risk addiction behavior.

* **Overall Model Accuracy:** `93.87%`
* **Training Dataset Split:** 80% Training (5,625 samples) / 20% Testing (1,875 samples)

### Classification Report

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Not Addicted** | 0.88 | 0.92 | 0.90 | 548 |
| **Addicted** | 0.97 | 0.95 | 0.96 | 1327 |
| **Macro Average** | 0.92 | 0.93 | 0.93 | 1875 |
| **Weighted Average** | 0.94 | 0.94 | 0.94 | 1875 |

### Confusion Matrix Breakdown
* **True Negatives (Correctly identified as Not Addicted):** 503
* **True Positives (Correctly identified as Addicted):** 1,257
* **False Positives (Incorrectly flagged as Addicted):** 45
* **False Negatives (Missed Addiction cases):** 70

---

## 🔍 Feature Importance (Key Drivers)

A feature importance analysis reveals that **social media usage** and **overall screen time** are the overwhelming driving forces behind the model's predictions, while demographic traits like gender and age have minor direct impacts.

| Rank | Feature | Importance Weight |
| :---: | :--- | :---: |
| 1 | `social_media_hours` | **35.50%** |
| 2 | `daily_screen_time_hours` | **29.36%** |
| 3 | `weekend_screen_time` | **19.24%** |
| 4 | `sleep_hours` | 2.60% |
| 5 | `work_study_hours` | 2.57% |
| 6 | `gaming_hours` | 2.45% |
| 7 | `notifications_per_day` | 2.36% |
| 8 | `app_opens_per_day` | 2.34% |
| 9 | `age` | 1.74% |
| 10 | `stress_level` | 0.60% |
| 11 | `academic_work_impact` | 0.35% |
| 12 | `gender_Male` | 0.33% |
| 13 | `gender_Other` | 0.31% |
| 14 | `gender_Female` | 0.25% |

---

## 🛠️ Tech Stack & Methods
* **Data Processing:** `pandas`, `numpy` (Ordinal mapping, One-Hot encoding for nominal categories)
* **Modeling:** `scikit-learn` (Random Forest Classifier)
* **Deployment & Frontend:** `Streamlit`/ `Streamlit Cloud`
