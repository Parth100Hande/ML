# =========================================================
# IMPORT LIBRARIES
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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

# Use first two columns
X = df.iloc[:, 0:2]

# Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =========================================================
# DBSCAN CLUSTERING
# =========================================================

from sklearn.cluster import DBSCAN

# Model
dbscan = DBSCAN(
    eps=0.5,
    min_samples=5
)

# Predict clusters
db_clusters = dbscan.fit_predict(X_scaled)

# Display labels
print(db_clusters)

# Visualization
plt.figure(figsize=(8,6))

plt.scatter(
    X_scaled[:,0],
    X_scaled[:,1],
    c=db_clusters
)

plt.title("DBSCAN Clustering")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()

# =========================================================
# AGGLOMERATIVE CLUSTERING
# =========================================================

from sklearn.cluster import AgglomerativeClustering

# Model
agg = AgglomerativeClustering(
    n_clusters=3
)

# Predict clusters
agg_clusters = agg.fit_predict(X_scaled)

# Visualization
plt.figure(figsize=(8,6))

plt.scatter(
    X_scaled[:,0],
    X_scaled[:,1],
    c=agg_clusters
)

plt.title("Agglomerative Clustering")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()

# =========================================================
# DENDROGRAM
# =========================================================

from scipy.cluster.hierarchy import dendrogram, linkage

linked = linkage(X_scaled, method='ward')

plt.figure(figsize=(12,6))

dendrogram(linked)

plt.title("Dendrogram")

plt.xlabel("Data Points")
plt.ylabel("Distance")

plt.show()


# =========================================================
# DIVISIVE CLUSTERING
# =========================================================

# Divisive clustering is not directly available
# in sklearn.

# We simulate divisive clustering using
# recursive KMeans splitting.

from sklearn.cluster import KMeans

# Initial split
kmeans = KMeans(
    n_clusters=2,
    random_state=42
)

div_clusters = kmeans.fit_predict(X_scaled)

# Visualization
plt.figure(figsize=(8,6))

plt.scatter(
    X_scaled[:,0],
    X_scaled[:,1],
    c=div_clusters
)

plt.title("Divisive Clustering")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()

# =========================================================
# HEATMAP
# =========================================================

plt.figure(figsize=(10,6))

sns.heatmap(df.corr(), annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.show()

# =========================================================
# PAIRPLOT
# =========================================================

sns.pairplot(df)

plt.show()


