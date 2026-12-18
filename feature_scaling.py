import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler


df = pd.read_csv("Mall_Customers.csv")


df = df.drop_duplicates()


X = df[[
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

scaled_df.to_csv("scaled_customers.csv", index=False)

joblib.dump(scaler, "scaler.pkl")

print("Scaled Data:")
print(scaled_df.head())

print("\nScaled Dataset Shape:")
print(scaled_df.shape)

print("\nFeature Scaling Completed Successfully!")