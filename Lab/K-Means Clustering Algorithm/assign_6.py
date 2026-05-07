# =========================================================
# IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("dataset.csv")

# Remove missing values
df = df.dropna()

print(df.head())

print(df.info())

# =========================================================
# FEATURE SELECTION
# =========================================================

# Example:
# Use first two numerical columns

X = df.iloc[:, 0:2]

print(X.head())

# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# =========================================================
# ELBOW METHOD
# =========================================================

wcss = []

for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42
    )

    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(8,6))

plt.plot(range(1,11), wcss, marker='o')

plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.title("Elbow Method")

plt.show()


# =========================================================
# K-MEANS CLUSTERING
# =========================================================

kmeans = KMeans(
    n_clusters=3,
    init='k-means++',
    random_state=42
)

# Train Model
y_kmeans = kmeans.fit_predict(X_scaled)

# Display Cluster Labels
print(y_kmeans)


# =========================================================
# CLUSTER VISUALIZATION
# =========================================================

plt.figure(figsize=(10,7))

# Cluster 1
plt.scatter(
    X_scaled[y_kmeans == 0, 0],
    X_scaled[y_kmeans == 0, 1],
    s=100,
    label='Cluster 1'
)

# Cluster 2
plt.scatter(
    X_scaled[y_kmeans == 1, 0],
    X_scaled[y_kmeans == 1, 1],
    s=100,
    label='Cluster 2'
)

# Cluster 3
plt.scatter(
    X_scaled[y_kmeans == 2, 0],
    X_scaled[y_kmeans == 2, 1],
    s=100,
    label='Cluster 3'
)

# Centroids
plt.scatter(
    kmeans.cluster_centers_[:,0],
    kmeans.cluster_centers_[:,1],
    s=300,
    marker='X',
    label='Centroids'
)

plt.title("K-Means Clustering")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.legend()

plt.show()


# =========================================================
# PAIRPLOT
# =========================================================

sns.pairplot(df)

plt.show()


# =========================================================
# HEATMAP
# =========================================================

plt.figure(figsize=(10,6))

sns.heatmap(df.corr(), annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.show()



