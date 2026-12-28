
import pandas as pd

# Load the original PaySim dataset
file_path = "paysim.csv"

transactions = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Total transactions:", len(transactions))

# Split the dataset
train_data = transactions[transactions["step"] <= 355]
test_data = transactions[transactions["step"] > 355]

# Display training data information
print("\nTraining Dataset")
print("Transactions:", len(train_data))
print("Fraud cases:", train_data["isFraud"].sum())

# Display testing data information
print("\nTesting Dataset")
print("Transactions:", len(test_data))
print("Fraud cases:", test_data["isFraud"].sum())

# Save datasets
train_data.to_csv("train_data.csv", index=False)
test_data.to_csv("test_data.csv", index=False)

print("\nTraining and testing datasets saved successfully!")
