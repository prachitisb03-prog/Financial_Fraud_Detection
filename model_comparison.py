import pandas as pd

comparison = {
    "Metric": [
        "Accuracy",
        "Fraud Precision",
        "Fraud Recall",
        "Fraud F1 Score",
        "Frauds Detected",
        "Frauds Missed",
        "False Alarms"
    ],
    "Baseline Model": [
        0.9985441,
        0.99,
        0.58,
        0.73,
        2462,
        1788,
        30
    ],
    "Model B - Graph Features": [
        0.9984456,
        0.91,
        0.60,
        0.72,
        2555,
        1695,
        246
    ]
}

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv("model_comparison.csv", index=False)

print("Model comparison saved successfully!")

print("\n")
print(comparison_df)