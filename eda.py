
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("Mall_Customers.csv")

sns.set_style("whitegrid")


plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Gender")
plt.title("Customer Gender Distribution")
plt.show()


plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="Age", bins=15, kde=True)
plt.title("Customer Age Distribution")
plt.show()


plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="Annual Income (k$)", bins=15, kde=True)
plt.title("Annual Income Distribution")
plt.show()

plt.figure(figsize=(6, 4))
sns.histplot(data=df, x="Spending Score (1-100)", bins=15, kde=True)
plt.title("Customer Spending Score Distribution")
plt.show()


plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="Age",
    y="Spending Score (1-100)",
    hue="Gender"
)
plt.title("Age vs Spending Score")
plt.show()


plt.figure(figsize=(7, 5))
sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Gender"
)
plt.title("Annual Income vs Spending Score")
plt.show()


plt.figure(figsize=(7, 5))
sns.heatmap(
    df.select_dtypes(include="number").corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Feature Correlation Heatmap")
plt.show()

print("EDA Completed Successfully!")
