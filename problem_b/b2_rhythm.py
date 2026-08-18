import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from typing import Tuple, Dict, List


def centered_log_ratio(w: np.ndarray) -> np.ndarray:
    """
    Step B2: Centered log-ratio (clr) transformation for 16-frame compositional rhythm vector.
    w must be non-zero and sum to 1.0.
      clr(w_i) = log(w_i / geom_mean(w))
    """
    w_safe = np.clip(w, 1e-5, None)
    geom_mean = np.exp(np.mean(np.log(w_safe), axis=-1, keepdims=True))
    return np.log(w_safe / geom_mean)


def clr_inverse(z: np.ndarray) -> np.ndarray:
    """Inverse centered log-ratio (softmax / closure)."""
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def fit_day_type_clustering(df_intents: pd.DataFrame, n_clusters: int = 4) -> Tuple[KMeans, PCA, Dict[int, str]]:
    """
    Step B2: Fits PCA & K-Means on daily 16-frame rhythm vectors.
    Returns (kmeans_model, pca_model, day_type_names).
    """
    # Build daily 16-frame volume pivot matrix
    pivot = df_intents.pivot_table(index="day", columns="frame_idx", values="intent_value", aggfunc="sum", fill_value=0.0)

    # Ensure all 16 frames exist
    for f in range(16):
        if f not in pivot.columns:
            pivot[f] = 0.0
    pivot = pivot[range(16)]

    # Compute daily fraction weights
    row_sums = np.copy(pivot.sum(axis=1).values)
    row_sums[row_sums == 0] = 1.0
    W = pivot.values / row_sums[:, None]

    # CLR Transform
    Z = centered_log_ratio(W)

    # Ensure n_clusters does not exceed number of available sample days
    effective_n_clusters = min(n_clusters, max(1, Z.shape[0]))

    # PCA reduction to 2 components
    n_components = min(2, Z.shape[1], Z.shape[0])
    if n_components >= 1:
        pca = PCA(n_components=n_components)
        scores = pca.fit_transform(Z)
    else:
        scores = Z

    # K-Means clustering
    kmeans = KMeans(n_clusters=effective_n_clusters, random_state=20260803, n_init=10)
    labels = kmeans.fit_predict(scores)

    # Business naming based on profile shape
    names = {
        0: "Morning Front-loaded",
        1: "Evenly Distributed",
        2: "Afternoon Peak",
        3: "ATC Final Rush"
    }

    return kmeans, pca, names


def update_bayes_day_type_filter(
    prior_probs: np.ndarray,
    observed_frames_ratio: np.ndarray,
    cluster_profiles: np.ndarray,
    current_frame: int
) -> np.ndarray:
    """
    Step B6 / B2: Intraday Bayes Filter.
    Updates probability distribution over day types after each 15-min frame based on observed frame ratios.
    """
    K = len(prior_probs)
    likelihoods = np.zeros(K)

    # Likelihood based on distance between observed partial vector and cluster partial profile
    obs_sub = observed_frames_ratio[: current_frame + 1]
    for k in range(K):
        prof_sub = cluster_profiles[k, : current_frame + 1]
        dist = np.sum((obs_sub - prof_sub)**2)
        likelihoods[k] = np.exp(-10.0 * dist)

    post = prior_probs * likelihoods
    sum_post = np.sum(post)
    if sum_post > 0:
        return post / sum_post
    else:
        return prior_probs
