import pandas as pd
mdbtrain=pd.read_csv("model_b_train.csv")
mdbtest=pd.read_csv("model_b_test.csv")
print(mdbtrain.shape)
print(mdbtest.shape)
print("\nTraining Dataset Columns:",mdbtrain.columns.tolist())
print("\nTesting Dataset Columns:",mdbtest.columns.tolist())
print("\nFraud Transactions in Training Dataset:",mdbtrain["isFraud"].sum())
print("\nFraud Transactions in Testing Dataset:",mdbtest["isFraud"].sum())