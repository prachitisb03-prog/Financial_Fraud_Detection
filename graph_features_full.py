import pandas as pd
import networkx as nx

# Load training dataset
print("Loading training data...")

train_data = pd.read_csv("train_data.csv")

print("Training data loaded successfully!")
print("Shape:", train_data.shape)

print("\nFirst 5 rows:")
print(train_data.head())
# Sort transactions by time

train_data = train_data.sort_values(by="step")

print("\nTransactions sorted by time!")
print(train_data[["step", "nameOrig", "nameDest"]].head())
# Calculate sender's historical transaction count

print("\nCalculating sender transaction history...")

# Count transactions per sender per time step
sender_step_counts = (
    train_data.groupby(["nameOrig", "step"])
    .size()
    .reset_index(name="transactions_in_step")
)

# Sort by account and time
sender_step_counts = sender_step_counts.sort_values(
    ["nameOrig", "step"]
)

# Calculate cumulative transactions
sender_step_counts["sender_previous_transactions"] = (
    sender_step_counts.groupby("nameOrig")["transactions_in_step"]
    .cumsum()
    - sender_step_counts["transactions_in_step"]
)

# Merge historical count into original transactions
train_data = train_data.merge(
    sender_step_counts[
        ["nameOrig", "step", "sender_previous_transactions"]
    ],
    on=["nameOrig", "step"],
    how="left"
)

print("\nSender historical features created!")
print(train_data[
    ["step", "nameOrig", "sender_previous_transactions"]
].head(10))

print("\nFeature calculation completed!")
# Calculate receiver's historical transaction count

print("\nCalculating receiver transaction history...")

# Count transactions received by each account at each step
receiver_step_counts = (
    train_data.groupby(["nameDest", "step"])
    .size()
    .reset_index(name="received_in_step")
)

# Sort by account and time
receiver_step_counts = receiver_step_counts.sort_values(
    ["nameDest", "step"]
)

# Calculate cumulative previous transactions received
receiver_step_counts["receiver_previous_transactions"] = (
    receiver_step_counts.groupby("nameDest")["received_in_step"]
    .cumsum()
    - receiver_step_counts["received_in_step"]
)

# Merge receiver history into transaction data
train_data = train_data.merge(
    receiver_step_counts[
        ["nameDest", "step", "receiver_previous_transactions"]
    ],
    on=["nameDest", "step"],
    how="left"
)

print("\nReceiver historical features created!")

print(train_data[
    ["step", "nameDest", "receiver_previous_transactions"]
].head(10))

print("\nFeature calculation completed!")
# Calculate historical transaction amounts

print("\nCalculating historical transaction amounts...")

# Sender's total previous transaction amount
sender_amounts = (
    train_data.groupby(["nameOrig", "step"])["amount"]
    .sum()
    .reset_index(name="sender_amount_in_step")
)

sender_amounts = sender_amounts.sort_values(["nameOrig", "step"])

sender_amounts["sender_previous_amount"] = (
    sender_amounts.groupby("nameOrig")["sender_amount_in_step"]
    .cumsum()
    - sender_amounts["sender_amount_in_step"]
)

# Receiver's total previous received amount
receiver_amounts = (
    train_data.groupby(["nameDest", "step"])["amount"]
    .sum()
    .reset_index(name="receiver_amount_in_step")
)

receiver_amounts = receiver_amounts.sort_values(["nameDest", "step"])

receiver_amounts["receiver_previous_amount"] = (
    receiver_amounts.groupby("nameDest")["receiver_amount_in_step"]
    .cumsum()
    - receiver_amounts["receiver_amount_in_step"]
)

# Merge sender historical amount
train_data = train_data.merge(
    sender_amounts[
        ["nameOrig", "step", "sender_previous_amount"]
    ],
    on=["nameOrig", "step"],
    how="left"
)

# Merge receiver historical amount
train_data = train_data.merge(
    receiver_amounts[
        ["nameDest", "step", "receiver_previous_amount"]
    ],
    on=["nameDest", "step"],
    how="left"
)

print("\nHistorical amount features created!")

print(train_data[
    [
        "step",
        "amount",
        "sender_previous_amount",
        "receiver_previous_amount"
    ]
].head(10))

print("\nFeature calculation completed!")
# Save training dataset with historical graph features

print("\nSaving Model B training dataset...")

train_data.to_csv("model_b_train.csv", index=False)

print("\nModel B training dataset saved successfully!")
print("Dataset shape:", train_data.shape)

print("\nNew graph feature columns:")
print(train_data[[
    "sender_previous_transactions",
    "receiver_previous_transactions",
    "sender_previous_amount",
    "receiver_previous_amount"
]].head())