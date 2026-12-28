
import pandas as pd
import networkx as nx

# Load a small sample of training data
transactions = pd.read_csv(
    "train_data.csv",
    nrows=10000
)

# Create a directed graph
G = nx.MultiDiGraph()

# Add transactions to the graph
for _, row in transactions.iterrows():
    G.add_edge(
        row["nameOrig"],
        row["nameDest"],
        amount=row["amount"],
        transaction_type=row["type"],
        step=row["step"],
        isFraud=row["isFraud"]
    )
    # Extract graph features for each account

graph_features = []

for node in G.nodes():

    in_degree = G.in_degree(node)
    out_degree = G.out_degree(node)
    total_degree = in_degree + out_degree

    graph_features.append({
        "account": node,
        "in_degree": in_degree,
        "out_degree": out_degree,
        "total_degree": total_degree
    })

# Convert features into a DataFrame
features_df = pd.DataFrame(graph_features)

# Display first 5 rows
print("\nGraph Features:")
print(features_df.head())

# Save graph features
features_df.to_csv("graph_features.csv", index=False)

print("\nGraph features saved successfully!")
# Merge graph features with transaction data

transactions = pd.read_csv("train_data.csv", nrows=10000)

# Rename account column for sender
sender_features = features_df.copy()
sender_features = sender_features.rename(columns={
    "account": "nameOrig",
    "in_degree": "sender_in_degree",
    "out_degree": "sender_out_degree",
    "total_degree": "sender_total_degree"
})

# Rename account column for receiver
receiver_features = features_df.copy()
receiver_features = receiver_features.rename(columns={
    "account": "nameDest",
    "in_degree": "receiver_in_degree",
    "out_degree": "receiver_out_degree",
    "total_degree": "receiver_total_degree"
})

# Merge sender features
transactions = transactions.merge(
    sender_features,
    on="nameOrig",
    how="left"
)

# Merge receiver features
transactions = transactions.merge(
    receiver_features,
    on="nameDest",
    how="left"
)

# Save final dataset
transactions.to_csv("model_b_sample.csv", index=False)

print("\nModel B sample created successfully!")
print(transactions.head())
print("\nShape:", transactions.shape)

# Display graph information
print("Graph created successfully!")
print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())
print("First 5 nodes:", list(G.nodes())[:5])
# Validate Model B dataset

print("\nFraud Distribution:")
print(transactions["isFraud"].value_counts())

print("\nMissing Values:")
print(transactions.isnull().sum())

print("\nGraph Feature Columns:")
print(transactions[[
    "sender_in_degree",
    "sender_out_degree",
    "sender_total_degree",
    "receiver_in_degree",
    "receiver_out_degree",
    "receiver_total_degree"
]].describe())

print("\nModel B dataset validation completed!")
# Prepare features and target for Model B

# Select numerical transaction and graph features
feature_columns = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "sender_in_degree",
    "sender_out_degree",
    "sender_total_degree",
    "receiver_in_degree",
    "receiver_out_degree",
    "receiver_total_degree"
]

X = transactions[feature_columns]
y = transactions["isFraud"]

print("\nInput Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nSelected Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())