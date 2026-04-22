from preprocessing import load_data
from metrics import calculate_metrics
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import numpy as np
import matplotlib.pyplot as plt


print("Loading Dataset...")

X_train, X_test, y_train, y_test, features = load_data()

print("Dataset Loaded")


# -------------------------
# DEFINE MODELS
# -------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=10
    ),

    "XGBoost": XGBClassifier(
        n_estimators=500,
        max_depth=8,
        learning_rate=0.03,
        subsample=0.9,
        colsample_bytree=0.8,
        eval_metric="logloss"
    )
}


# -------------------------
# TRAIN & STORE RESULTS
# -------------------------
results = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    metrics = calculate_metrics(model, X_test, y_test)

    results[name] = {
        "Accuracy": metrics["Accuracy"],
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
        "F1": metrics["F1"],
        "AUC": metrics["AUC"]
    }


# -------------------------
# PRINT RESULTS
# -------------------------
print("\n==============================")
print("FINAL MODEL RESULTS")
print("==============================")

for model_name, metric in results.items():

    print(f"\n{model_name}")
    for key, value in metric.items():
        print(f"{key}: {round(value, 3)}")


# -------------------------
# CONVERT TO TABLE
# -------------------------
df = pd.DataFrame(results).T

print("\n==============================")
print("FINAL RESULT TABLE")
print("==============================")

print(df)


# -------------------------
# PROFESSIONAL BAR GRAPH
# -------------------------
metrics_list = df.columns
models_names = df.index

x = np.arange(len(models_names))
width = 0.15

plt.figure(figsize=(12,6))

for i, metric in enumerate(metrics_list):
    plt.bar(x + i*width, df[metric], width, label=metric)

plt.xticks(x + width, models_names)
plt.ylabel("Score")
plt.title("Model Performance Comparison")
plt.legend()

plt.tight_layout()

# ✅ SAVE + SHOW
plt.savefig("static/model_comparison.png")
plt.show()


# -------------------------
# ACCURACY ONLY GRAPH
# -------------------------
plt.figure(figsize=(8,5))

accuracy = df["Accuracy"]

plt.bar(accuracy.index, accuracy.values)

plt.title("Accuracy Comparison")
plt.ylabel("Accuracy")

plt.xticks(rotation=0)

plt.tight_layout()


plt.savefig("static/accuracy.png")
plt.show()


print("\n✅ Graphs saved in 'static' folder AND displayed")