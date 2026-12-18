import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# Page settings
st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

st.title("Mall Customer Segmentation")
st.write("Customer Segmentation using Unsupervised Machine Learning")

# Load datasets
df = pd.read_csv("Mall_Customers.csv")
X = pd.read_csv("scaled_customers.csv")
results = pd.read_csv("clustering_results.csv")

# Sidebar
st.sidebar.title("Navigation")

menu = st.sidebar.selectbox(
    "Choose an Option",
    [
        "Dataset Overview",
        "Customer Analysis",
        "Clustering Models",
        "Model Evaluation"
    ]
)

# 1. Dataset Overview
if menu == "Dataset Overview":

    st.header("Dataset Overview")

    st.write("First Five Records")
    st.dataframe(df.head())

    st.write("Last Five Records")
    st.dataframe(df.tail())

    col1, col2 = st.columns(2)

    col1.metric("Total Customers", len(df))
    col2.metric("Total Features", len(df.columns))

    st.write("Statistical Description")
    st.dataframe(df.describe())


# 2. Customer Analysis
elif menu == "Customer Analysis":

    st.header("Customer Analysis")

    st.subheader("Gender Distribution")

    fig, ax = plt.subplots()
    sns.countplot(data=df, x="Gender", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Age vs Spending Score")

    fig, ax = plt.subplots()
    sns.scatterplot(
        data=df,
        x="Age",
        y="Spending Score (1-100)",
        hue="Gender",
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Annual Income vs Spending Score")

    fig, ax = plt.subplots()
    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Gender",
        ax=ax
    )
    st.pyplot(fig)
    plt.close(fig)


# 3. Clustering Models
elif menu == "Clustering Models":

    st.header("Clustering Models")

    model_name = st.selectbox(
        "Select Clustering Algorithm",
        ["K-Means", "DBSCAN", "Agglomerative"]
    )

    if model_name == "K-Means":
        labels = results["KMeans_Cluster"]

    elif model_name == "DBSCAN":
        labels = results["DBSCAN_Cluster"]

    else:
        labels = results["Agglomerative_Cluster"]

    plot_data = df.copy()
    plot_data["Cluster"] = labels

    st.write("Customer Cluster Results")
    st.dataframe(plot_data)

    st.subheader("Customer Clusters")

    fig, ax = plt.subplots()

    sns.scatterplot(
        data=plot_data,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="viridis",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)


# 4. Model Evaluation
elif menu == "Model Evaluation":

    st.header("Model Evaluation")

    model_scores = {}

    for name, column in [
        ("K-Means", "KMeans_Cluster"),
        ("DBSCAN", "DBSCAN_Cluster"),
        ("Agglomerative", "Agglomerative_Cluster")
    ]:

        labels = results[column].values
        valid = labels != -1

        if name == "DBSCAN":
            score_data = X[valid]
            score_labels = labels[valid]
        else:
            score_data = X
            score_labels = labels

        if 1 < len(set(score_labels)) < len(score_labels):
            score = silhouette_score(score_data, score_labels)
            model_scores[name] = round(score, 3)
        else:
            model_scores[name] = "Not Available"

    st.write("Silhouette Scores")

    for name, score in model_scores.items():
        st.write(f"**{name}:** {score}")