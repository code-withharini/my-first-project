import pandas as pd
import joblib

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering


X = pd.read_csv("scaled_customers.csv")


kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(X)

print("K-Means Clustering Completed!")
print("Number of Clusters:", len(set(kmeans_labels)))


joblib.dump(kmeans, "kmeans_model.pkl")





dbscan = DBSCAN(eps=0.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(X)

print("\nDBSCAN Clustering Completed!")
print("Cluster Labels:", set(dbscan_labels))



agg_model = AgglomerativeClustering(n_clusters=5)
agg_labels = agg_model.fit_predict(X)

print("\nAgglomerative Clustering Completed!")
print("Number of Clusters:", len(set(agg_labels)))



results = pd.DataFrame({
    "KMeans_Cluster": kmeans_labels,
    "DBSCAN_Cluster": dbscan_labels,
    "Agglomerative_Cluster": agg_labels
})

results.to_csv("clustering_results.csv", index=False)

print("\nAll Clustering Models Trained Successfully!")