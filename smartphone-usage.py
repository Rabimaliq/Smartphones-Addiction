import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Load Dataset
df = pd.read_csv("Smartphone_Usage_Analysis.csv")
#print(df.info())

# Drop unwanted columns
df_clean = df.drop(columns=['transaction_id', 'user_id'])

# Handle missing values
mode_addiction = df_clean['addiction_level'].mode()[0]
df['addiction_level'] = df['addiction_level'].fillna(mode_addiction)

# Map ordinal Data
mapping = {'Low': 0, 'Medium': 1, 'High': 2}


df['stress_level'] = df['stress_level'].map(mapping)
df['academic_work_impact'] = df['academic_work_impact'].map(mapping)
df['addiction_level'] = df['addiction_level'].map(mapping)

# One-Hot Encod the Gender column
df_encoded = pd.get_dummies(df_clean, columns=['gender'], dtype=int)

# Seperate features x and y
x = df[['age', 'gender', 'daily_screen_time_hours', 'social_media_hours', 
        'gaming_hours', 'work_study_hours', 'sleep_hours', 'notifications_per_day', 
        'app_opens_per_day', 'weekend_screen_time', 'stress_level', 'academic_work_impact']]

y = df['addicted_label']

# Convert all the text columns to numbers automatically
x_encoded = pd.get_dummies(x, columns=['gender'],dtype=int)

# Train-Test-Split
x_train, x_test, y_train, y_test = train_test_split(
    x_encoded,y, test_size=0.25, random_state=42, stratify=y
)

feature_names = x_train.columns

# Check samples 
print("Training Samples:", x_train.shape[0])
print("Testing Samples:", x_test.shape[0])

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(x_train, y_train)

# Evaluate Performance
y_pred = model.predict(x_test)
class_names = ['Not Addicted', 'Addicted']

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# Print accuracy results
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Confusion Matrix:", cm)
print("Detailed Performance Report:")
print(classification_report(y_test, y_pred, target_names=class_names))

# Feature Importances
importances = model.feature_importances_
idx = np.argsort(importances)

print("Top Features Driving Addiction Predictions:")

for i in range(len(idx)):
    print(f"{i+1}. {feature_names[idx[i]]}: {importances[idx[i]]*100:.2f}%")

# Visualization

# Histogram Grid
df.hist(figsize=(10, 12), bins=15, edgecolor="white")
plt.tight_layout()
plt.show()


#Feature Importance Bar Chart
data = {
    "Feature": [
        "social_media_hours",
        "daily_screen_time_hours",
        "weekend_screen_time",
        "sleep_hours",
        "gaming_hours",
        "work_study_hours",
        "notifications_per_day",
        "app_opens_per_day",
        "age",
        "stress_level",
        "gender_Other",
        "gender_Female",
        "gender_Male",
        "academic_work_impact",
    ],
         "Importances":[
        35.80,
        31.69,
        17.16,
        2.55,
        2.53,
        2.50,
        2.29,
        2.20,
        1.75,
        0.64,
        0.30,
        0.30,
        0.28,
        0.00,
    ],
    }
df = pd.DataFrame(data).sort_values(by="Importances", ascending=True)
plt.figure(figsize=(10, 6))
bars = plt.barh(df["Feature"], df["Importances"], color="royalblue", edgecolor="none")
for bar in bars:
    width = bar.get_width()
    plt.text(
        width + 0.5,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.2f}%",
        va="center",
        ha="left",
        fontsize=9,
    )

plt.title("Top Features Driving Addiction Predictions", fontsize=14, pad=15)
plt.xlabel("Importance Percentage (%)", fontsize=12)
plt.xlim(0, 42)  # Give room for text labels
plt.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# Confusion Matrix Plotting
cm = np.array([[503, 45], [80, 1247]])

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    cbar=True,
)

plt.title("Addiction Model Confusion Matrix", fontsize=14, pad=15)
plt.xlabel("Predicted Labels", fontsize=12)
plt.ylabel("True Labels", fontsize=12)
plt.tight_layout()
plt.show()


import pickle

# 1. Save the trained Random Forest model
with open('addiction_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# 2. Save the list of encoded columns 
model_columns = list(x_encoded.columns)
with open('model_columns.pkl', 'wb') as f:
    pickle.dump(model_columns, f)

print("Files saved successfully! Look for 'addiction_model.pkl' and 'model_columns.pkl' in your folder.")
