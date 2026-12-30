import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

X, _ = make_blobs(n_samples=300, centers=4, random_state=7)

def evaluate(data):
    ks, inertia, sil = range(2, 9), [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(data)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(data, km.labels_))
    return list(ks), inertia, sil

ks, inertia, sil = evaluate(X)
for k, i, s in zip(ks, inertia, sil):
    print(f"k={k} inertia={i:8.1f} silhouette={s:.3f}")
best_k = ks[int(np.argmax(sil))]
print("Best k:", best_k)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ks, inertia, "o-")
ax[0].set(title="Elbow curve", xlabel="k", ylabel="Inertia")
ax[1].plot(ks, sil, "o-")
ax[1].set(title="Silhouette score", xlabel="k")
plt.tight_layout()
plt.savefig("elbow_silhouette.png", dpi=150)
plt.show()

km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(X)
plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=km.labels_, s=18)
plt.scatter(*km.cluster_centers_.T, c="red", marker="X", s=220, edgecolors="black")
plt.title(f"K-Means clusters (k={best_k})")
plt.tight_layout()
plt.savefig("blob_clusters.png", dpi=150)
plt.show()

# Mall Customers style data (synthetic): income in k$, spending score 1-100
rng = np.random.default_rng(42)
groups = [((25, 20), 25), ((25, 80), 25), ((55, 50), 80), ((88, 18), 35), ((88, 82), 35)]
M = np.vstack([rng.normal(c, (7, 8), size=(n, 2)) for c, n in groups])
M = np.clip(M, [10, 1], [140, 100])

ks, inertia, sil = evaluate(M)
k = ks[int(np.argmax(sil))]
print(f"\nMall best k: {k} (silhouette {max(sil):.3f})")
km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(M)
df = pd.DataFrame(M, columns=["income", "score"]).assign(cluster=km.labels_)
print(df.groupby("cluster").agg(income=("income", "mean"),
                                score=("score", "mean"),
                                customers=("score", "size")).round(1))

plt.figure(figsize=(7, 5))
plt.scatter(M[:, 0], M[:, 1], c=km.labels_, s=22)
plt.scatter(*km.cluster_centers_.T, c="red", marker="X", s=220, edgecolors="black")
plt.xlabel("Annual income (k$)")
plt.ylabel("Spending score")
plt.title("Customer segments")
plt.tight_layout()
plt.savefig("mall_segments.png", dpi=150)
plt.show()