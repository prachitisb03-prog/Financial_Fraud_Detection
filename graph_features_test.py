import pandas as pd

# Load training and testing datasets
print("Loading training data...")
train_data = pd.read_csv("train_data.csv")

print("Loading test data...")
test_data = pd.read_csv("test_data.csv")

print("\nDatasets loaded successfully!")
print("Training data shape:", train_data.shape)
print("Testing data shape:", test_data.shape)

# Sort test transactions chronologically
test_data = test_data.sort_values(by="step")

print("\nTest transactions sorted by time!")
print(test_data[["step", "nameOrig", "nameDest"]].head())
# Calculate historical features using training and test activity

print("\nCalculating sender historical features...")


def calculate_history(train, test, account_column, prefix):

    # Aggregate training transactions by account and time step
    train_summary = (
        train.groupby([account_column, "step"])
        .agg(
            transaction_count=("amount", "size"),
            transaction_amount=("amount", "sum")
        )
        .reset_index()
    )

    # Aggregate test transactions by account and time step
    test_summary = (
        test.groupby([account_column, "step"])
        .agg(
            transaction_count=("amount", "size"),
            transaction_amount=("amount", "sum")
        )
        .reset_index()
    )

    # Combine account activity across both datasets
    all_summary = pd.concat(
        [train_summary, test_summary],
        ignore_index=True
    )

    # Sort chronologically for each account
    all_summary = all_summary.sort_values(
        [account_column, "step"]
    )

    # Calculate previous transaction count
    all_summary["previous_transactions"] = (
        all_summary.groupby(account_column)["transaction_count"]
        .cumsum()
        - all_summary["transaction_count"]
    )

    # Calculate previous transaction amount
    all_summary["previous_amount"] = (
        all_summary.groupby(account_column)["transaction_amount"]
        .cumsum()
        - all_summary["transaction_amount"]
    )

    # Keep only the features needed for merging
    history = all_summary[
        [
            account_column,
            "step",
            "previous_transactions",
            "previous_amount"
        ]
    ]

    # Rename columns
    history = history.rename(columns={
        "previous_transactions": prefix + "_previous_transactions",
        "previous_amount": prefix + "_previous_amount"
    })

    return history


# Sender history
sender_history = calculate_history(
    train_data,
    test_data,
    "nameOrig",
    "sender"
)

# Receiver history
receiver_history = calculate_history(
    train_data,
    test_data,
    "nameDest",
    "receiver"
)

print("\nHistorical account activity calculated!")
# Merge sender historical features
test_data = test_data.merge(
    sender_history,
    on=["nameOrig", "step"],
    how="left"
)

# Merge receiver historical features
test_data = test_data.merge(
    receiver_history,
    on=["nameDest", "step"],
    how="left"
)

print("\nHistorical features merged successfully!")

# Display feature columns
print(test_data[[
    "step",
    "nameOrig",
    "nameDest",
    "sender_previous_transactions",
    "receiver_previous_transactions",
    "sender_previous_amount",
    "receiver_previous_amount"
]].head(10))

# Check missing values
print("\nMissing historical features:")
print(test_data[[
    "sender_previous_transactions",
    "receiver_previous_transactions",
    "sender_previous_amount",
    "receiver_previous_amount"
]].isnull().sum())

print("\nTest feature shape:", test_data.shape)
test_data.to_csv("model_b_test.csv", index=False)
print("Final test dataset saved successfully!")