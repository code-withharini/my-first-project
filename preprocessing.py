
import pandas as pd


df = pd.read_csv("Mall_Customers.csv")


print("Missing Values:")
print(df.isnull().sum())


print("\nDuplicate Records:")
print(df.duplicated().sum())


df = df.drop_duplicates()

df = df.drop(columns=["CustomerID"])

X = df[[
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]


print("\nSelected Features:")
print(X.head())

print("\nFeature Selection Completed!")
print("Final Dataset Shape:", X.shape)
