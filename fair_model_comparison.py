import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack, csr_matrix

# Load datasets
train_data = pd.read_csv("model_b_train.csv")
test_data = pd.read_csv("model_b_test.csv")

print("Training shape:", train_data.shape)
print("Testing shape:", test_data.shape)
print("Datasets loaded successfully!")
# Original numerical transaction features
numeric_features = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

# Historical graph-based features
graph_features = [
    "sender_previous_transactions",
    "receiver_previous_transactions",
    "sender_previous_amount",
    "receiver_previous_amount"
]

# Target variable
y_train = train_data["isFraud"]
y_test = test_data["isFraud"]

# Prepare transaction features
X_train = train_data[numeric_features + ["type"]]
X_test = test_data[numeric_features + ["type"]]

print("Common transaction features:", X_train.shape[1])
print("Historical graph features:", len(graph_features))
# Encode transaction type
encoder = OneHotEncoder(handle_unknown="ignore")

train_type = encoder.fit_transform(train_data[["type"]])
test_type = encoder.transform(test_data[["type"]])

# Convert numerical features to sparse matrices
X_train_numeric = csr_matrix(train_data[numeric_features].values)
X_test_numeric = csr_matrix(test_data[numeric_features].values)

# Combine numerical features and encoded transaction type
X_train_common = hstack([X_train_numeric, train_type]).tocsr()
X_test_common = hstack([X_test_numeric, test_type]).tocsr()

print("Model A common training features:", X_train_common.shape)
print("Model A common testing features:", X_test_common.shape)
print("Transaction type encoding completed!")
# Add historical graph features to Model B
X_train_graph = csr_matrix(train_data[graph_features].values)
X_test_graph = csr_matrix(test_data[graph_features].values)

X_train_model_b = hstack([
    X_train_common,
    X_train_graph
]).tocsr()

X_test_model_b = hstack([
    X_test_common,
    X_test_graph
]).tocsr()

print("Model A features:", X_train_common.shape[1])
print("Model B features:", X_train_model_b.shape[1])
print("Model B training shape:", X_train_model_b.shape)
print("Model B testing shape:", X_test_model_b.shape)
# Define the same Random Forest settings for both models
model_a = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model_b = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Both models initialized with identical parameters!")
# Train Model A
print("\nTraining Model A...")
model_a.fit(X_train_common, y_train)

print("Model A training completed!")
# Train Model B
print("\nTraining Model B...")
model_b.fit(X_train_model_b, y_train)

print("Model B training completed!")
# Evaluate Model A
print("\n========== MODEL A EVALUATION ==========")

predictions_a = model_a.predict(X_test_common)

print("\nClassification Report:")
print(classification_report(y_test, predictions_a))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions_a))


# Evaluate Model B
print("\n========== MODEL B EVALUATION ==========")

predictions_b = model_b.predict(X_test_model_b)

print("\nClassification Report:")
print(classification_report(y_test, predictions_b))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions_b))
# Save fair model comparison results

comparison = pd.DataFrame({
    "Metric": [
        "Precision",
        "Recall",
        "F1-Score",
        "Fraud Detected",
        "Fraud Missed",
        "False Alarms"
    ],
    "Model A": [
        0.95,
        0.77,
        0.85,
        3277,
        973,
        188
    ],
    "Model B": [
        0.53,
        0.90,
        0.67,
        3822,
        428,
        3381
    ]
})

comparison.to_csv("fair_model_comparison_results.csv", index=False)

print("\nFair comparison results saved successfully!")