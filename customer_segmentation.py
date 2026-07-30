import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# Load dataset
df = pd.read_csv("Mall_Customers.csv")

print("First 5 rows:")
print(df.head())


# Dataset information
print("\nDataset Information:")
print(df.info())


# Selecting features for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]


# Data Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Elbow Method to find clusters

wcss = []

for i in range(1, 11):
    model = KMeans(n_clusters=i, random_state=42)
    model.fit(X_scaled)
    wcss.append(model.inertia_)


plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig("elbow_method.png")
plt.show()


# Applying K-Means with 5 clusters

kmeans = KMeans(
    n_clusters=5,
    random_state=42
)

df["Cluster"] = kmeans.fit_predict(X_scaled)


# Display cluster details

print("\nClustered Data:")
print(df.head())


# Visualization

plt.figure(figsize=(8,5))

sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Cluster",
    palette="viridis",
    s=100
)

plt.title("Customer Segmentation")
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")

plt.savefig("customer_segments.png")

plt.show()


# Save final output

df.to_csv("Segmented_Customers.csv", index=False)

print("\nCustomer segmentation completed successfully!")
