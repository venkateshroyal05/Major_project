def print_results(accuracy, precision, recall, f1, roc_auc):

    print("\n==============================")
    print("FINAL RESULT SECTION")
    print("==============================")

    print("Model Predicted Accuracy :", round(accuracy*100,2), "%")
    print("Precision :", round(precision*100,2), "%")
    print("Recall :", round(recall*100,2), "%")
    print("F1 Score :", round(f1*100,2), "%")
    print("ROC-AUC :", round(roc_auc,3))