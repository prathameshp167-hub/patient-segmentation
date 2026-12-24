from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
FEATURES = ["age", "visits", "cost"]


def train():
    rng = np.random.default_rng(42)
    # (mean age, mean visits, mean cost) for four synthetic groups of 250
    groups = [(25, 3, 600), (35, 6, 3000), (65, 20, 800), (60, 14, 3500)]
    rows = np.vstack([rng.normal(g, (7, 1.8, 250), (250, 3)) for g in groups])
    data = pd.DataFrame(rows, columns=FEATURES).clip(lower=0).round()

    scaled = StandardScaler().fit_transform(data)
    metrics = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(scaled)
        metrics.append({"k": k, "wcss": float(km.inertia_),
                        "silhouette": float(silhouette_score(scaled, km.labels_))})
    print(pd.DataFrame(metrics).round(3).to_string(index=False))
    best_k = max(metrics, key=lambda m: m["silhouette"])["k"]

    model = make_pipeline(StandardScaler(),
                          KMeans(n_clusters=best_k, n_init=10, random_state=42))
    model.fit(data)
    centres = model[0].inverse_transform(model[1].cluster_centers_)
    mean = data.mean()
    names = {}
    for i, (age, visits, cost) in enumerate(centres):
        names[i] = (f"C{i + 1}: {'Older' if age > mean.age else 'Younger'}, "
                    f"{'frequent' if visits > mean.visits else 'occasional'} visits, "
                    f"{'higher' if cost > mean.cost else 'lower'} cost")

    bundle = {"model": model, "names": names, "centres": centres.tolist(),
              "mean": mean.to_dict(), "metrics": metrics,
              "wcss": float(model[1].inertia_),
              "sample": data.sample(200, random_state=1).values.tolist()}
    joblib.dump(bundle, MODEL_PATH)
    print("\nCentroids:", pd.DataFrame(centres, columns=FEATURES,
                                       index=names.values()).round(1), sep="\n")
    print("WCSS:", round(bundle["wcss"], 2))
    return bundle


if __name__ == "__main__":
    train()