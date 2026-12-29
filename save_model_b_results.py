import pandas as pd

results = {
    "Model": ["Model B - Graph-Based Random Forest"],
    "Accuracy": [0.9984456],
    "Fraud Precision": [0.91],
    "Fraud Recall": [0.60],
    "Fraud F1 Score": [0.72],
    "True Positives": [2555],
    "False Positives": [246],
    "False Negatives": [1695]
}

results_df = pd.DataFrame(results)

results_df.to_csv("model_b_results.csv", index=False)

print("\nModel B evaluation results saved successfully!")