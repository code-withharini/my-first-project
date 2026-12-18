
import pandas as pd


df = pd.read_csv("Mall_Customers.csv")


print("\nFirst 5 Records:")
print(df.head())


print("\nLast 5 Records:")
print(df.tail())


print("\nDataset Shape:")
print(df.shape)


print("\nDataset Information:")
df.info()


print("\nStatistical Description:")
print(df.describe())


print("\nMissing Values:")
print(df.isnull().sum())


print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nData Loading Completed Successfully!")
