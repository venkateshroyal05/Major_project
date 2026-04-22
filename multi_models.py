import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("Churn_Modelling.csv")

# Preprocessing
data = data.drop(["RowNumber", "CustomerId", "Surname"], axis=1)

data["Gender"] = data["Gender"].map({"Male":1, "Female":0})
data = pd.get_dummies(data, columns=["Geography"], drop_first=True)

X = data.drop("Exited", axis=1)
y = data["Exited"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

results = {}

# Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

results["Logistic Regression"] = [
    accuracy_score(y_test, y_pred),
    precision_score(y_test, y_pred),
    recall_score(y_test, y_pred),
    roc_auc_score(y_test, lr.predict_proba(X_test)[:,1])
]

# Random Forest
rf = RandomForestClassifier(n_estimators=200)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

results["Random Forest"] = [
    accuracy_score(y_test, y_pred),
    precision_score(y_test, y_pred),
    recall_score(y_test, y_pred),
    roc_auc_score(y_test, rf.predict_proba(X_test)[:,1])
]

# XGBoost
xgb = XGBClassifier(eval_metric="logloss")
xgb.fit(X_train, y_train)
y_pred = xgb.predict(X_test)

results["XGBoost"] = [
    accuracy_score(y_test, y_pred),
    precision_score(y_test, y_pred),
    recall_score(y_test, y_pred),
    roc_auc_score(y_test, xgb.predict_proba(X_test)[:,1])
]

# Convert to DataFrame
df = pd.DataFrame(results, index=["Accuracy", "Precision", "Recall", "AUC"])

print(df)

# Bar Chart (Main)
df.T.plot(kind="bar", figsize=(10,6))

plt.title("Model Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(loc="lower right")

plt.show()