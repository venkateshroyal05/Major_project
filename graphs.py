import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure static folder exists
os.makedirs("static", exist_ok=True)


# -------------------------
# CONFUSION MATRIX GRAPH
# -------------------------
def plot_confusion_matrix(cm, model_name):

    plt.figure(figsize=(5,4))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    filename = f"static/confusion_{model_name}.png"
    plt.savefig(filename)
    plt.close()


# -------------------------
# ROC CURVE GRAPH
# -------------------------
def plot_roc_curve(fpr, tpr, auc_score, model_name):

    plt.figure(figsize=(5,4))

    plt.plot(fpr, tpr, label=f"AUC = {round(auc_score, 3)}")

    plt.plot([0,1], [0,1], linestyle='--')

    plt.title(f"ROC Curve - {model_name}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend()

    plt.tight_layout()

    filename = f"static/roc_{model_name}.png"
    plt.savefig(filename)
    plt.close()