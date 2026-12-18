import pandas as pd
from sklearn.metrics import silhouette_score


X = pd.read_csv("scaled_customers.csv")


results = pd.read_csv("clustering_results.csv")



def evaluate_model(X, labels, model_name):

    
    if model_name == "DBSCAN":
        valid = labels != -1
        X = X[valid]
        labels = labels[valid]

    
    if len(set(labels)) < 2 or len(set(labels)) >= len(labels):
        print(model_name, ": Silhouette Score cannot be calculated")
    else:
        score = silhouette_score(X, labels)
        print(model_name, "Silhouette Score:", round(score, 3))



evaluate_model(
    X,
    results["KMeans_Cluster"].values,
    "K-Means"
)

evaluate_model(
    X,
    results["DBSCAN_Cluster"].values,
    "DBSCAN"
)


evaluate_model(
    X,
    results["Agglomerative_Cluster"].values,
    "Agglomerative"
)

print("\nModel Evaluation Completed!")