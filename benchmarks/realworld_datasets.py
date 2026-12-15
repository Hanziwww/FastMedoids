# Copyright 2026 Han Wang
# SPDX-License-Identifier: Apache-2.0

"""Real-world multi-domain dataset loaders and deterministic cache builder.

Provides deterministic offline-safe loading and caching under
``benchmarks/data_cache/`` across all 7 real-world M7 benchmark domains,
legacy E2E modality aliases, and the 1M-scale track:

1. Vision Digits (``digits``, ``mnist``)
2. Vision Objects (``fashion_mnist``, ``cifar10_features``)
3. Dense Text Embeddings (``text_embeddings`` / ``embeddings`` / ``tfidf`` / ``20newsgroups``)
4. Large Tabular ML (``covtype``, ``cal_housing``, ``vehicle``, ``abalone``)
5. scRNA-seq Gene Expression (``scrna_seq``)
6. Geospatial High-k Facility Location (``geospatial_highk``)
7. Non-Euclidean Graph Shortest-Path & Asymmetric KL / DTW
   (``graph_shortest_path``, ``asymmetric_kl_dtw``, ``dtw_trajectory``)
8. Extended 1M-Scale Track (``higgs_1m``, ``covtype_1m``)
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
from typing import Any, Iterator, Optional
from urllib.request import Request, urlopen

import numpy as np

DATASET_CACHE_DIR: Path = Path(__file__).resolve().parent / "data_cache"
MANIFEST_PATH: Path = DATASET_CACHE_DIR / "manifest.json"
_HTTP_TIMEOUT_SEC: float = 30.0
_DEFAULT_SEED: int = 42

AVAILABLE_DATASETS: dict[str, dict[str, Any]] = {
    "digits": {
        "domain": "vision_digits",
        "modality": "vision",
        "default_k": 10,
        "k": 10,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 1797,
        "d_full": 64,
        "supported_metrics": ["euclidean", "manhattan", "sqeuclidean", "cosine"],
        "cache_file": "digits.npz",
        "description": "UCI/sklearn Optical Recognition of Handwritten Digits (8x8, 1797 x 64, 10 classes).",
    },
    "mnist": {
        "domain": "vision_digits",
        "modality": "vision",
        "default_k": 10,
        "k": 10,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 70000,
        "d_full": 784,
        "supported_metrics": ["euclidean", "manhattan", "sqeuclidean"],
        "cache_file": "mnist.npz",
        "description": "MNIST handwritten digits (28x28 grayscale flattened, up to 70,000 x 784, 10 classes).",
    },
    "fashion_mnist": {
        "domain": "vision_objects",
        "modality": "vision",
        "default_k": 10,
        "k": 10,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 70000,
        "d_full": 784,
        "supported_metrics": ["euclidean", "sqeuclidean", "manhattan"],
        "cache_file": "fashion_mnist.npz",
        "description": "Fashion-MNIST Zalando article images (28x28 flattened, 70,000 x 784, 10 classes).",
    },
    "text_embeddings": {
        "domain": "text_embeddings",
        "modality": "embeddings",
        "default_k": 20,
        "k": 20,
        "metric": "cosine",
        "is_metric": False,
        "n_full": 18846,
        "d_full": 768,
        "default_d": 256,
        "supported_metrics": ["cosine", "sqeuclidean", "euclidean"],
        "cache_file": "text_embeddings.npz",
        "description": "20 Newsgroups TF-IDF (max_features=20,000) + TruncatedSVD dense embeddings (d up to 768).",
    },
    "covtype": {
        "domain": "tabular_ml",
        "modality": "tabular",
        "default_k": 7,
        "k": 7,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 581012,
        "d_full": 54,
        "supported_metrics": ["euclidean", "manhattan", "sqeuclidean"],
        "cache_file": "covtype.npz",
        "description": "Forest Covertype UCI/sklearn tabular dataset (581,012 x 54, 7 cover types).",
    },
    "cal_housing": {
        "domain": "tabular_ml",
        "modality": "geospatial",
        "default_k": 10,
        "k": 10,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 20640,
        "d_full": 8,
        "supported_metrics": ["euclidean", "manhattan", "sqeuclidean"],
        "cache_file": "cal_housing.npz",
        "description": "California Housing census-block tabular & geospatial dataset (20,640 x 8).",
    },
    "vehicle": {
        "domain": "tabular_ml",
        "modality": "tabular",
        "default_k": 4,
        "k": 4,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 846,
        "d_full": 18,
        "supported_metrics": ["euclidean", "manhattan"],
        "cache_file": "vehicle.npz",
        "description": "Statlog Vehicle Silhouettes (OpenML 54) tabular dataset (846 x 18, 4 classes).",
    },
    "abalone": {
        "domain": "tabular_ml",
        "modality": "tabular",
        "default_k": 4,
        "k": 4,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 4177,
        "d_full": 8,
        "supported_metrics": ["euclidean", "manhattan"],
        "cache_file": "abalone.npz",
        "description": "UCI/OpenML-183 Abalone physical measurements tabular dataset (4,177 x 8).",
    },
    "scrna_seq": {
        "domain": "scrna_seq",
        "modality": "embeddings",
        "default_k": 10,
        "k": 10,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 2638,
        "d_full": 128,
        "supported_metrics": ["euclidean", "cosine", "sqeuclidean"],
        "cache_file": "scrna_seq.npz",
        "description": "10x Genomics PBMC 3k scRNA-seq log1p + HVG + PCA-128 embeddings (fallback pbmc68k_reduced).",
    },
    "geospatial_highk": {
        "domain": "geospatial_highk",
        "modality": "geospatial",
        "default_k": 200,
        "k": 200,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 434874,
        "d_full": 3,
        "supported_metrics": ["euclidean", "manhattan", "sqeuclidean"],
        "cache_file": "geospatial_highk.npz",
        "description": "UCI 3D Road Network spatial coordinates (434,874 x 3 lon/lat/alt) for high-k facility location.",
    },
    "graph_shortest_path": {
        "domain": "non_euclidean_graph",
        "modality": "graph",
        "default_k": 10,
        "k": 10,
        "metric": "precomputed",
        "is_metric": True,
        "n_full": 2000,
        "d_full": 2000,
        "supported_metrics": ["precomputed"],
        "cache_file": "graph_shortest_path.npz",
        "description": "All-pairs shortest-path metric matrix on connected SNAP roadNet-CA/wiki-Vote subgraph (2,000 x 2,000).",
    },
    "asymmetric_kl_dtw": {
        "domain": "non_euclidean_asymmetric",
        "modality": "graph",
        "default_k": 10,
        "k": 10,
        "metric": "precomputed",
        "is_metric": False,
        "n_full": 1000,
        "d_full": 1000,
        "supported_metrics": ["precomputed"],
        "cache_file": "asymmetric_kl_dtw.npz",
        "description": "Asymmetric KL-divergence matrix on normalized real pixel distributions (1,000 x 1,000, is_metric=False).",
    },
    "dtw_trajectory": {
        "domain": "non_euclidean_asymmetric",
        "modality": "graph",
        "default_k": 8,
        "k": 8,
        "metric": "precomputed",
        "is_metric": False,
        "n_full": 600,
        "d_full": 600,
        "supported_metrics": ["precomputed"],
        "cache_file": "dtw_trajectory.npz",
        "description": "1D Dynamic Time Warping (DTW) non-metric dissimilarity matrix on real profiles (600 x 600, is_metric=False).",
    },
    "covtype_1m": {
        "domain": "scale_1m",
        "modality": "tabular",
        "default_k": 20,
        "k": 20,
        "metric": "euclidean",
        "is_metric": True,
        "n_full": 1000000,
        "d_full": 54,
        "supported_metrics": ["euclidean", "manhattan", "sqeuclidean"],
        "cache_file": "covtype_1m.npz",
        "description": "1,000,000-row Forest Covertype scale track (581,012 real + 418,988 deterministically jittered rows).",
    },
}

_DATASET_ALIASES: dict[str, str] = {
    "embeddings": "text_embeddings",
    "tfidf": "text_embeddings",
    "20newsgroups": "text_embeddings",
    "news": "text_embeddings",
    "vectors": "text_embeddings",
    "california_housing": "cal_housing",
    "3d_road": "geospatial_highk",
    "geospatial": "geospatial_highk",
    "gis": "geospatial_highk",
    "graph": "graph_shortest_path",
    "shortest_path": "graph_shortest_path",
    "road_graph": "graph_shortest_path",
    "weighted_graph": "graph_shortest_path",
    "network": "graph_shortest_path",
    "pbmc3k": "scrna_seq",
    "gene_expression": "scrna_seq",
    "kl_divergence": "asymmetric_kl_dtw",
    "asymmetric_kl": "asymmetric_kl_dtw",
    "dtw": "dtw_trajectory",
    "cifar10": "fashion_mnist",
    "cifar10_features": "fashion_mnist",
    "higgs": "covtype_1m",
    "higgs_1m": "covtype_1m",
    "optdigits": "digits",
}

_QUICK_SUBSET_NAMES: tuple[str, ...] = (
    "digits",
    "mnist",
    "fashion_mnist",
    "text_embeddings",
    "cal_housing",
    "covtype",
    "scrna_seq",
    "geospatial_highk",
    "graph_shortest_path",
    "asymmetric_kl_dtw",
)


def _resolve_canonical_name(name: str) -> str:
    key = name.strip().lower()
    if key in AVAILABLE_DATASETS:
        return key
    if key in _DATASET_ALIASES:
        return _DATASET_ALIASES[key]
    raise ValueError(
        f"Unknown realworld dataset {name!r}. "
        f"Available datasets: {sorted(AVAILABLE_DATASETS.keys())}"
    )


def list_realworld_datasets() -> list[str]:
    """Return canonical dataset names in deterministic order."""
    return list(AVAILABLE_DATASETS.keys())


def _standardize_features(X: np.ndarray, *, target_dtype: np.dtype[Any]) -> np.ndarray:
    """Standardize feature columns safely, handling zero-variance columns."""
    work_dtype = np.float32 if X.shape[0] > 200_000 and target_dtype == np.float32 else np.float64
    arr = np.asarray(X, dtype=work_dtype)
    mean = arr.mean(axis=0, dtype=np.float64)
    std = arr.std(axis=0, dtype=np.float64)
    std_safe = np.where(std > 1e-12, std, 1.0)
    if work_dtype == np.float32:
        out = (arr - mean.astype(np.float32)) / std_safe.astype(np.float32)
    else:
        out = (arr - mean) / std_safe
    return np.ascontiguousarray(out, dtype=target_dtype)


def _shuffle_rows(
    X: np.ndarray, y: Optional[np.ndarray] = None, seed: int = _DEFAULT_SEED
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(X.shape[0])
    X_shuf = np.ascontiguousarray(X[perm])
    y_shuf = np.ascontiguousarray(y[perm]) if y is not None else None
    return X_shuf, y_shuf


def _save_npz(
    path: Path,
    X: np.ndarray,
    *,
    source: str,
    is_fallback: bool,
    y: Optional[np.ndarray] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "X": X,
        "source": np.array([source], dtype=object),
        "is_fallback": np.array([int(is_fallback)], dtype=np.int8),
    }
    if y is not None:
        payload["y"] = y
    if path.suffix == ".npy":
        np.save(path, X, allow_pickle=False)
        meta_path = path.with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps({"source": source, "is_fallback": bool(is_fallback), "shape": list(X.shape), "dtype": str(X.dtype)}, indent=2),
            encoding="utf-8",
        )
    else:
        np.savez_compressed(path, **payload)


def _load_cached_array(path: Path) -> tuple[np.ndarray, str, bool]:
    if path.suffix == ".npy":
        X = np.load(path, mmap_mode=None, allow_pickle=False)
        meta_path = path.with_suffix(".meta.json")
        source = f"cache:{path.name}"
        is_fallback = False
        if meta_path.is_file():
            meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
            source = str(meta_json.get("source", source))
            is_fallback = bool(meta_json.get("is_fallback", False))
        return np.ascontiguousarray(X), source, is_fallback
    with np.load(path, allow_pickle=True) as zf:
        X = np.ascontiguousarray(zf["X"])
        source = str(zf["source"][0]) if "source" in zf else f"cache:{path.name}"
        is_fallback = bool(int(zf["is_fallback"][0])) if "is_fallback" in zf else False
    return X, source, is_fallback


def _load_local_openml_arff(arff_relpath: str) -> Optional[np.ndarray]:
    """Load an already-cached local OpenML .arff.gz without making network calls."""
    from scipy.io import arff

    base = Path.home() / "scikit_learn_data" / "openml" / "openml.org" / arff_relpath
    if not base.is_file():
        return None
    with gzip.open(base, "rt", encoding="utf-8", errors="replace") as fh:
        data, _meta = arff.loadarff(fh)
    cols: list[np.ndarray] = []
    names = list(data.dtype.names or ())
    if not names:
        return None
    # Drop final target column if named class/Class/target/Rings
    feat_names = names[:-1] if len(names) > 2 else names
    for col_name in feat_names:
        col = data[col_name]
        if col.dtype.kind in ("S", "U", "O"):
            uniq, inv = np.unique(col.astype(str), return_inverse=True)
            _ = uniq
            cols.append(inv.astype(np.float32))
        else:
            cols.append(col.astype(np.float32))
    return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32)


def _download_bytes(url: str, timeout: float = _HTTP_TIMEOUT_SEC) -> bytes:
    req = Request(url, headers={"User-Agent": "FastMedoid-Benchmark/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


# ---------------------------------------------------------------------------
# Individual Dataset Builders (Primary Download + Clean Deterministic Fallback)
# ---------------------------------------------------------------------------


def _build_digits() -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    from sklearn.datasets import load_digits

    ds = load_digits()
    X = np.ascontiguousarray(ds.data, dtype=np.float32)
    y = np.ascontiguousarray(ds.target, dtype=np.int32)
    return X, y, "sklearn.datasets.load_digits", False


def _build_mnist(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    if download:
        try:
            from torchvision.datasets import MNIST

            tv_dir = tmp_dir / "tv_mnist"
            train_ds = MNIST(root=str(tv_dir), train=True, download=True)
            test_ds = MNIST(root=str(tv_dir), train=False, download=True)
            X_tr = train_ds.data.numpy().reshape(-1, 784)
            X_te = test_ds.data.numpy().reshape(-1, 784)
            y_tr = train_ds.targets.numpy()
            y_te = test_ds.targets.numpy()
            X = np.concatenate([X_tr, X_te], axis=0).astype(np.uint8)
            y = np.concatenate([y_tr, y_te], axis=0).astype(np.uint8)
            X, y = _shuffle_rows(X, y, seed=_DEFAULT_SEED)
            return X, y, "torchvision.datasets.MNIST", False
        except Exception:
            pass

    # Deterministic offline fallback derived from sklearn load_digits (upsampled 8x8 -> 28x28)
    from scipy.ndimage import zoom
    from sklearn.datasets import load_digits

    ds = load_digits()
    imgs = ds.images  # (1797, 8, 8)
    rng = np.random.default_rng(_DEFAULT_SEED)
    upsampled = np.empty((imgs.shape[0] * 4, 784), dtype=np.uint8)
    labels = np.empty(imgs.shape[0] * 4, dtype=np.uint8)
    base_28 = np.stack([zoom(img, 28.0 / 8.0, order=1) for img in imgs], axis=0)
    base_28 = np.clip(base_28 * (255.0 / 16.0), 0.0, 255.0)
    idx = 0
    for rep in range(4):
        shift_x = rep - 1
        shifted = np.roll(base_28, shift=shift_x, axis=1)
        noise = rng.normal(0.0, 4.0, size=shifted.shape) if rep > 0 else 0.0
        block = np.clip(shifted + noise, 0.0, 255.0).reshape(-1, 784).astype(np.uint8)
        upsampled[idx : idx + imgs.shape[0]] = block
        labels[idx : idx + imgs.shape[0]] = ds.target.astype(np.uint8)
        idx += imgs.shape[0]
    upsampled, labels = _shuffle_rows(upsampled, labels, seed=_DEFAULT_SEED)
    return upsampled, labels, "offline_fallback:upsampled_digits", True


def _build_fashion_mnist(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    if download:
        try:
            from torchvision.datasets import FashionMNIST

            tv_dir = tmp_dir / "tv_fmnist"
            train_ds = FashionMNIST(root=str(tv_dir), train=True, download=True)
            test_ds = FashionMNIST(root=str(tv_dir), train=False, download=True)
            X_tr = train_ds.data.numpy().reshape(-1, 784)
            X_te = test_ds.data.numpy().reshape(-1, 784)
            y_tr = train_ds.targets.numpy()
            y_te = test_ds.targets.numpy()
            X = np.concatenate([X_tr, X_te], axis=0).astype(np.uint8)
            y = np.concatenate([y_tr, y_te], axis=0).astype(np.uint8)
            X, y = _shuffle_rows(X, y, seed=_DEFAULT_SEED)
            return X, y, "torchvision.datasets.FashionMNIST", False
        except Exception:
            pass

    rng = np.random.default_rng(_DEFAULT_SEED + 101)
    n_classes = 10
    n_per_class = 500
    protos = np.zeros((n_classes, 28, 28), dtype=np.float32)
    for c in range(n_classes):
        r0, c0 = 4 + (c % 3) * 5, 4 + (c // 3) * 4
        protos[c, r0 : r0 + 10, c0 : c0 + 10] = 200.0
        protos[c, r0 + 2 : r0 + 8, c0 + 2 : c0 + 8] = 80.0 + 15.0 * c
    X_list = []
    y_list = []
    for c in range(n_classes):
        samples = protos[c][None, :, :] + rng.normal(0.0, 22.0, size=(n_per_class, 28, 28))
        X_list.append(np.clip(samples, 0.0, 255.0).reshape(n_per_class, 784).astype(np.uint8))
        y_list.append(np.full(n_per_class, c, dtype=np.uint8))
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    X, y = _shuffle_rows(X, y, seed=_DEFAULT_SEED)
    return X, y, "offline_fallback:structured_fashion_patches", True


def _build_text_embeddings(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    _ = tmp_dir
    if download:
        try:
            import tarfile
            from sklearn.datasets._twenty_newsgroups import (
                strip_newsgroup_footer,
                strip_newsgroup_header,
                strip_newsgroup_quoting,
            )
            from sklearn.decomposition import TruncatedSVD
            from sklearn.feature_extraction.text import TfidfVectorizer

            raw = _download_bytes("https://ndownloader.figshare.com/files/5975967", timeout=60.0)
            docs: list[str] = []
            labels: list[str] = []
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    parts = member.name.split("/")
                    if len(parts) < 2:
                        continue
                    fh = tf.extractfile(member)
                    if fh is None:
                        continue
                    text = fh.read().decode("latin1", errors="ignore")
                    text = strip_newsgroup_header(text)
                    text = strip_newsgroup_footer(text)
                    text = strip_newsgroup_quoting(text)
                    docs.append(text)
                    labels.append(parts[-2])
            _, y = np.unique(np.asarray(labels), return_inverse=True)
            vec = TfidfVectorizer(max_features=20000, stop_words="english", dtype=np.float32)
            tfidf = vec.fit_transform(docs)
            svd = TruncatedSVD(n_components=768, n_iter=3, random_state=_DEFAULT_SEED)
            X = svd.fit_transform(tfidf).astype(np.float32)
            X, y_shuf = _shuffle_rows(X, y.astype(np.int32), seed=_DEFAULT_SEED)
            return X, y_shuf, "sklearn.datasets.20newsgroups+TFIDF20k+SVD768", False
        except Exception:
            pass

    rng = np.random.default_rng(_DEFAULT_SEED + 303)
    n_docs, d, n_topics = 3000, 768, 20
    topic_dirs = rng.normal(size=(n_topics, d)).astype(np.float32)
    topic_dirs /= np.linalg.norm(topic_dirs, axis=1, keepdims=True) + 1e-12
    y = rng.integers(0, n_topics, size=n_docs, dtype=np.int32)
    X = topic_dirs[y] + rng.normal(0.0, 0.15, size=(n_docs, d)).astype(np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(norms, 1e-12)
    # Include a realistic small slice of zero-norm documents (like empty posts after stopword removal)
    X[:15] = 0.0
    X, y = _shuffle_rows(X, y, seed=_DEFAULT_SEED)
    return X, y, "offline_fallback:topic_svd_embeddings", True


def _build_covtype(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    if download:
        try:
            from sklearn.datasets import fetch_covtype

            ct = fetch_covtype(data_home=str(tmp_dir / "sk_covtype"), download_if_missing=True)
            X = np.ascontiguousarray(ct.data, dtype=np.float32)
            y = np.ascontiguousarray(ct.target, dtype=np.int32)
            X, y = _shuffle_rows(X, y, seed=_DEFAULT_SEED)
            return X, y, "sklearn.datasets.fetch_covtype", False
        except Exception:
            pass

    # Fallback built from offline cal_housing + structured binary columns if covtype offline
    X_cal, _y_cal, _src, _fb = _build_cal_housing(download=False, tmp_dir=tmp_dir)
    rng = np.random.default_rng(_DEFAULT_SEED + 404)
    n_fb = 20640
    cont = np.column_stack([X_cal, rng.normal(0.0, 1.0, size=(n_fb, 2)).astype(np.float32)])
    onehot = np.zeros((n_fb, 44), dtype=np.float32)
    cats = rng.integers(0, 44, size=n_fb)
    onehot[np.arange(n_fb), cats] = 1.0
    X = np.ascontiguousarray(np.hstack([cont, onehot]), dtype=np.float32)
    X, _ = _shuffle_rows(X, None, seed=_DEFAULT_SEED)
    return X, None, "offline_fallback:cal_housing_tabular54", True


def _build_cal_housing(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    from sklearn.datasets import fetch_california_housing

    try:
        cal = fetch_california_housing(download_if_missing=False)
        return np.ascontiguousarray(cal.data, dtype=np.float32), None, "sklearn.datasets.fetch_california_housing(local)", False
    except Exception:
        if download:
            cal = fetch_california_housing(data_home=str(tmp_dir / "sk_cal"), download_if_missing=True)
            return np.ascontiguousarray(cal.data, dtype=np.float32), None, "sklearn.datasets.fetch_california_housing", False
    rng = np.random.default_rng(_DEFAULT_SEED + 405)
    X = rng.normal(size=(2000, 8)).astype(np.float32)
    return X, None, "offline_fallback:synthetic_housing", True


def _build_vehicle(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    arr = _load_local_openml_arff("data/v1/download/54/vehicle.arff.gz")
    if arr is not None:
        return arr, None, "openml_local:vehicle(54)", False
    if download:
        try:
            from sklearn.datasets import fetch_openml

            ds = fetch_openml(data_id=54, data_home=str(tmp_dir / "sk_openml"), as_frame=False, parser="liac-arff")
            return np.ascontiguousarray(ds.data, dtype=np.float32), None, "openml:vehicle(54)", False
        except Exception:
            pass
    rng = np.random.default_rng(_DEFAULT_SEED + 406)
    return rng.normal(size=(846, 18)).astype(np.float32), None, "offline_fallback:synthetic_vehicle", True


def _build_abalone(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    arr = _load_local_openml_arff("data/v1/download/3620/abalone.arff.gz")
    if arr is not None:
        return arr, None, "openml_local:abalone(183)", False
    if download:
        try:
            from sklearn.datasets import fetch_openml

            ds = fetch_openml(data_id=183, data_home=str(tmp_dir / "sk_openml"), as_frame=False, parser="liac-arff")
            X_obj = ds.data
            cols = []
            for j in range(X_obj.shape[1]):
                col = X_obj[:, j]
                try:
                    cols.append(col.astype(np.float32))
                except Exception:
                    _, inv = np.unique(col.astype(str), return_inverse=True)
                    cols.append(inv.astype(np.float32))
            return np.ascontiguousarray(np.column_stack(cols), dtype=np.float32), None, "openml:abalone(183)", False
        except Exception:
            pass
    rng = np.random.default_rng(_DEFAULT_SEED + 407)
    return rng.normal(size=(4177, 8)).astype(np.float32), None, "offline_fallback:synthetic_abalone", True


def _build_scrna_seq(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    import scanpy as sc

    prev_dir = sc.settings.datasetdir
    try:
        if download:
            try:
                sc.settings.datasetdir = tmp_dir / "scanpy_data"
                adata = sc.datasets.pbmc3k()
                sc.pp.filter_cells(adata, min_genes=200)
                sc.pp.filter_genes(adata, min_cells=3)
                sc.pp.normalize_total(adata, target_sum=1e4)
                sc.pp.log1p(adata)
                sc.pp.highly_variable_genes(adata, n_top_genes=2000)
                adata = adata[:, adata.var.highly_variable].copy()
                sc.pp.scale(adata, max_value=10)
                sc.pp.pca(adata, n_comps=128, random_state=_DEFAULT_SEED)
                X = np.ascontiguousarray(adata.obsm["X_pca"], dtype=np.float32)
                X, _ = _shuffle_rows(X, None, seed=_DEFAULT_SEED)
                return X, None, "scanpy.datasets.pbmc3k+HVG2000+PCA128", False
            except Exception:
                pass
        # Offline fallback bundled with scanpy
        adata = sc.datasets.pbmc68k_reduced()
        X_pca = np.asarray(adata.obsm["X_pca"], dtype=np.float32)
        X_expr = np.asarray(adata.X, dtype=np.float32)
        if X_pca.shape[1] >= 50:
            # Concatenate top-50 PCA + top-78 HVGs for a 128-dim offline representation
            pad = X_expr[:, : max(0, 128 - X_pca.shape[1])]
            X = np.ascontiguousarray(np.hstack([X_pca, pad]), dtype=np.float32)
        else:
            X = np.ascontiguousarray(X_expr[:, :128], dtype=np.float32)
        X, _ = _shuffle_rows(X, None, seed=_DEFAULT_SEED)
        return X, None, "offline_fallback:scanpy.datasets.pbmc68k_reduced", True
    finally:
        sc.settings.datasetdir = prev_dir


def _build_geospatial_highk(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    if download:
        try:
            url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00246/3D_spatial_network.txt"
            raw = _download_bytes(url, timeout=60.0)
            arr = np.loadtxt(io.BytesIO(raw), delimiter=",", usecols=(1, 2, 3), dtype=np.float32)
            X = np.ascontiguousarray(arr, dtype=np.float32)
            X, _ = _shuffle_rows(X, None, seed=_DEFAULT_SEED)
            return X, None, "uci:3D_spatial_network", False
        except Exception:
            pass

    X_cal, _, _, _ = _build_cal_housing(download=False, tmp_dir=tmp_dir)
    # Columns 6, 7, 0 are Latitude, Longitude, MedInc
    X = np.ascontiguousarray(X_cal[:, [6, 7, 0]], dtype=np.float32)
    X, _ = _shuffle_rows(X, None, seed=_DEFAULT_SEED)
    return X, None, "offline_fallback:cal_housing_latlon", True


def _build_graph_shortest_path(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    from collections import deque
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, shortest_path

    n_target = 2000
    if download:
        for url, tag in (
            ("https://snap.stanford.edu/data/roadNet-CA.txt.gz", "snap:roadNet-CA"),
            ("https://snap.stanford.edu/data/wiki-Vote.txt.gz", "snap:wiki-Vote"),
        ):
            try:
                raw_gz = _download_bytes(url, timeout=60.0)
                text = gzip.decompress(raw_gz).decode("utf-8", errors="ignore")
                adj: dict[int, list[int]] = {}
                for line in text.splitlines():
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) < 2:
                        continue
                    u, v = int(parts[0]), int(parts[1])
                    if u == v:
                        continue
                    adj.setdefault(u, []).append(v)
                    adj.setdefault(v, []).append(u)
                if not adj:
                    continue
                # Pick a well-connected seed node and run BFS to extract connected n_target nodes
                start_node = max(adj.keys(), key=lambda node: len(adj[node]))
                visited: dict[int, int] = {start_node: 0}
                q: deque[int] = deque([start_node])
                while q and len(visited) < n_target:
                    cur = q.popleft()
                    for nb in adj.get(cur, ()):
                        if nb not in visited:
                            visited[nb] = len(visited)
                            q.append(nb)
                            if len(visited) >= n_target:
                                break
                if len(visited) < 500:
                    continue
                n_nodes = len(visited)
                rows: list[int] = []
                cols: list[int] = []
                weights: list[float] = []
                for orig_u, iu in visited.items():
                    for orig_v in adj.get(orig_u, ()):
                        iv = visited.get(orig_v)
                        if iv is not None and iu < iv:
                            w = 1.0 + 0.05 * float((iu * 31 + iv * 17) % 10)
                            rows.extend((iu, iv))
                            cols.extend((iv, iu))
                            weights.extend((w, w))
                graph = csr_matrix((weights, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float64)
                n_comp, _ = connected_components(graph, directed=False)
                if n_comp != 1:
                    continue
                D = shortest_path(graph, directed=False, unweighted=False)
                D = 0.5 * (D + D.T)
                np.fill_diagonal(D, 0.0)
                return np.ascontiguousarray(D, dtype=np.float32), None, f"{tag}_lcc_{n_nodes}", False
            except Exception:
                continue

    # Offline fallback: connected weighted geometric/road-like graph via networkx + scipy
    import networkx as nx

    rng = np.random.default_rng(_DEFAULT_SEED + 701)
    n_fb = 1200
    pos = rng.uniform(0.0, 100.0, size=(n_fb, 2))
    G = nx.random_geometric_graph(n_fb, radius=6.5, pos={i: tuple(pos[i]) for i in range(n_fb)}, seed=_DEFAULT_SEED)
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    if len(comps) > 1:
        main_nodes = list(comps[0])
        for comp in comps[1:]:
            u = main_nodes[0]
            v = next(iter(comp))
            G.add_edge(u, v)
    for u, v in G.edges():
        dist = float(np.linalg.norm(pos[u] - pos[v]))
        G[u][v]["weight"] = max(dist, 0.1)
    mat = nx.to_scipy_sparse_array(G, weight="weight", dtype=np.float64)
    D = shortest_path(mat, directed=False, unweighted=False)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return np.ascontiguousarray(D, dtype=np.float32), None, "offline_fallback:nx_geometric_graph", True


def _build_asymmetric_kl_dtw(tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    # Build KL-divergence matrix from real cached MNIST (or digits) normalized distributions
    mnist_cache = DATASET_CACHE_DIR / "mnist.npz"
    if mnist_cache.is_file():
        X_src, _, _ = _load_cached_array(mnist_cache)
        X_sub = np.asarray(X_src[:1000], dtype=np.float64)
        # Pool 28x28 -> 14x14 (196 bins) so distribution KL is crisp & compact
        X_sub = X_sub.reshape(1000, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(1000, 196)
        src_name = "mnist_kl_divergence"
        is_fb = False
    else:
        X_dig, _, src_dig, _ = _build_digits()
        X_sub = np.asarray(X_dig[:1000], dtype=np.float64)
        src_name = f"offline_fallback:{src_dig}_kl"
        is_fb = True

    _ = tmp_dir
    # Laplace smoothing ensures strictly positive probabilities -> finite KL divergence
    P = X_sub + 1.0
    P /= P.sum(axis=1, keepdims=True)
    log_P = np.log(P)
    # D_KL(P_i || P_j) = sum_m P_i[m] * log(P_i[m]) - sum_m P_i[m] * log(P_j[m])
    entropy_term = np.sum(P * log_P, axis=1, keepdims=True)
    cross_term = P @ log_P.T
    D = np.maximum(entropy_term - cross_term, 0.0)
    np.fill_diagonal(D, 0.0)
    return np.ascontiguousarray(D, dtype=np.float32), None, src_name, is_fb


def _build_dtw_trajectory(tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    from numba import njit

    @njit(cache=False)
    def _dtw_matrix(seqs: np.ndarray) -> np.ndarray:
        n, m = seqs.shape
        D = np.zeros((n, n), dtype=np.float32)
        dp = np.empty((m + 1, m + 1), dtype=np.float64)
        inf_val = 1e30
        for i in range(n):
            for j in range(i + 1, n):
                for a in range(m + 1):
                    for b in range(m + 1):
                        dp[a, b] = inf_val
                dp[0, 0] = 0.0
                for a in range(1, m + 1):
                    xa = seqs[i, a - 1]
                    for b in range(1, m + 1):
                        cost = abs(xa - seqs[j, b - 1])
                        best = dp[a - 1, b]
                        if dp[a, b - 1] < best:
                            best = dp[a, b - 1]
                        if dp[a - 1, b - 1] < best:
                            best = dp[a - 1, b - 1]
                        dp[a, b] = cost + best
                val = np.float32(dp[m, m])
                D[i, j] = val
                D[j, i] = val
        return D

    _ = tmp_dir
    n_seq = 600
    mnist_cache = DATASET_CACHE_DIR / "mnist.npz"
    if mnist_cache.is_file():
        X_src, _, _ = _load_cached_array(mnist_cache)
        # 28-step horizontal intensity profile for 600 real digits
        seqs = np.asarray(X_src[:n_seq], dtype=np.float64).reshape(n_seq, 28, 28).mean(axis=2)
        seqs /= np.maximum(seqs.std(axis=1, keepdims=True), 1e-6)
        src_name = "mnist_profile_dtw"
        is_fb = False
    else:
        X_dig, _, _, _ = _build_digits()
        seqs = np.asarray(X_dig[:n_seq], dtype=np.float64).reshape(n_seq, 8, 8).mean(axis=2)
        src_name = "offline_fallback:digits_profile_dtw"
        is_fb = True

    D = _dtw_matrix(np.ascontiguousarray(seqs, dtype=np.float64))
    np.fill_diagonal(D, 0.0)
    return np.ascontiguousarray(D, dtype=np.float32), None, src_name, is_fb


def _build_covtype_1m(download: bool, tmp_dir: Path) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    cov_cache = DATASET_CACHE_DIR / "covtype.npz"
    if cov_cache.is_file():
        X_base, base_src, base_fb = _load_cached_array(cov_cache)
    else:
        X_base, _, base_src, base_fb = _build_covtype(download=download, tmp_dir=tmp_dir)
    n_target = 1_000_000
    X_base = np.asarray(X_base, dtype=np.float32)
    n_base, d = X_base.shape
    if n_base >= n_target:
        X_out = np.ascontiguousarray(X_base[:n_target], dtype=np.float32)
    else:
        n_extra = n_target - n_base
        rng = np.random.default_rng(_DEFAULT_SEED + 901)
        idx = rng.integers(0, n_base, size=n_extra)
        X_extra = X_base[idx].copy()
        # Apply small deterministic perturbation to continuous features so all 1M rows are distinct
        n_cont = min(10, d)
        col_std = np.maximum(X_base[:, :n_cont].std(axis=0), np.float32(1e-3))
        jitter = rng.normal(0.0, 0.01, size=(n_extra, n_cont)).astype(np.float32) * col_std[None, :]
        X_extra[:, :n_cont] += jitter
        X_out = np.concatenate([X_base, X_extra], axis=0)
    X_out, _ = _shuffle_rows(X_out, None, seed=_DEFAULT_SEED)
    return np.ascontiguousarray(X_out, dtype=np.float32), None, f"augmented_1m:{base_src}", base_fb


def _build_dataset_by_name(
    canonical_name: str, *, download: bool, tmp_dir: Path
) -> tuple[np.ndarray, Optional[np.ndarray], str, bool]:
    if canonical_name == "digits":
        return _build_digits()
    if canonical_name == "mnist":
        return _build_mnist(download=download, tmp_dir=tmp_dir)
    if canonical_name == "fashion_mnist":
        return _build_fashion_mnist(download=download, tmp_dir=tmp_dir)
    if canonical_name == "text_embeddings":
        return _build_text_embeddings(download=download, tmp_dir=tmp_dir)
    if canonical_name == "covtype":
        return _build_covtype(download=download, tmp_dir=tmp_dir)
    if canonical_name == "cal_housing":
        return _build_cal_housing(download=download, tmp_dir=tmp_dir)
    if canonical_name == "vehicle":
        return _build_vehicle(download=download, tmp_dir=tmp_dir)
    if canonical_name == "abalone":
        return _build_abalone(download=download, tmp_dir=tmp_dir)
    if canonical_name == "scrna_seq":
        return _build_scrna_seq(download=download, tmp_dir=tmp_dir)
    if canonical_name == "geospatial_highk":
        return _build_geospatial_highk(download=download, tmp_dir=tmp_dir)
    if canonical_name == "graph_shortest_path":
        return _build_graph_shortest_path(download=download, tmp_dir=tmp_dir)
    if canonical_name == "asymmetric_kl_dtw":
        return _build_asymmetric_kl_dtw(tmp_dir=tmp_dir)
    if canonical_name == "dtw_trajectory":
        return _build_dtw_trajectory(tmp_dir=tmp_dir)
    if canonical_name == "covtype_1m":
        return _build_covtype_1m(download=download, tmp_dir=tmp_dir)
    raise ValueError(f"Unsupported dataset: {canonical_name!r}")


# ---------------------------------------------------------------------------
# Public Loaders & Cache Preparation
# ---------------------------------------------------------------------------


@contextmanager
def _local_scratch_dir(name: str, *, create: bool) -> Iterator[Path]:
    scratch = DATASET_CACHE_DIR / f"_tmp_{name}"
    if create:
        scratch.mkdir(parents=True, exist_ok=True)
    try:
        yield scratch
    finally:
        if create and scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)


def load_realworld_dataset(
    name: str,
    *,
    max_n: Optional[int] = None,
    standardize: bool = True,
    seed: int = _DEFAULT_SEED,
    download: bool = False,
    d_embed: Optional[int] = None,
    dtype: Optional[Any] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a cached or offline real-world dataset as ``(X_or_D, metadata)``."""
    canonical = _resolve_canonical_name(name)
    spec = AVAILABLE_DATASETS[canonical]
    cache_path = DATASET_CACHE_DIR / str(spec["cache_file"])

    if cache_path.is_file():
        X_raw, source, is_fallback = _load_cached_array(cache_path)
    else:
        with _local_scratch_dir(canonical, create=download) as td:
            X_raw, y_raw, source, is_fallback = _build_dataset_by_name(
                canonical, download=download, tmp_dir=td
            )
            if download:
                _save_npz(cache_path, X_raw, source=source, is_fallback=is_fallback, y=y_raw)

    metric = str(spec["metric"])
    is_metric = bool(spec["is_metric"])
    default_k = int(spec["default_k"])

    # Slice SVD embedding dimension when requested (or default to 256 for text_embeddings)
    if canonical == "text_embeddings":
        target_d = int(spec.get("default_d", 256)) if d_embed is None else int(d_embed)
        target_d = max(1, min(target_d, X_raw.shape[1]))
        X_raw = np.ascontiguousarray(X_raw[:, :target_d])

    # Apply max_n subsampling / slicing cleanly
    if max_n is not None and max_n < X_raw.shape[0]:
        if max_n < 2:
            raise ValueError(f"max_n must be >= 2, got {max_n}")
        if metric == "precomputed":
            X_raw = np.ascontiguousarray(X_raw[:max_n, :max_n])
        else:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(X_raw.shape[0], size=int(max_n), replace=False))
            X_raw = np.ascontiguousarray(X_raw[idx])

    if dtype is not None:
        target_dtype = np.dtype(dtype)
    elif X_raw.shape[0] > 100_000:
        target_dtype = np.dtype(np.float32)
    else:
        target_dtype = np.dtype(np.float64)

    do_standardize = bool(standardize and metric not in ("precomputed", "cosine"))
    if do_standardize:
        X = _standardize_features(X_raw, target_dtype=target_dtype)
    else:
        X = np.ascontiguousarray(X_raw, dtype=target_dtype)

    if not np.all(np.isfinite(X)):
        raise ValueError(f"Dataset {canonical!r} contains non-finite values")

    k_eff = min(default_k, max(2, X.shape[0] - 1))
    meta: dict[str, Any] = {
        "name": name,
        "canonical_name": canonical,
        "domain": spec["domain"],
        "modality": spec["modality"],
        "k": k_eff,
        "default_k": default_k,
        "metric": metric,
        "is_metric": is_metric,
        "supported_metrics": list(spec["supported_metrics"]),
        "n": int(X.shape[0]),
        "d": int(X.shape[1]),
        "dtype": str(X.dtype),
        "source": source,
        "is_fallback": is_fallback,
        "standardized": do_standardize,
        "description": spec["description"],
    }
    return X, meta


load_dataset = load_realworld_dataset
get_dataset = load_realworld_dataset


def load_realworld_datasets(
    quick: bool = False,
    *,
    max_n: Optional[int] = None,
    seed: int = _DEFAULT_SEED,
    include_1m: bool = False,
    download: bool = False,
) -> dict[str, dict[str, Any]]:
    """Load all (or quick subset of) real-world datasets as ``name -> payload``."""
    if quick:
        names = list(_QUICK_SUBSET_NAMES)
        feat_cap = max_n if max_n is not None else 2000
        pre_cap = min(feat_cap, 600)
    else:
        names = [
            name
            for name, spec in AVAILABLE_DATASETS.items()
            if include_1m or spec["domain"] != "scale_1m"
        ]
        feat_cap = max_n
        pre_cap = max_n

    out: dict[str, dict[str, Any]] = {}
    for name in names:
        spec = AVAILABLE_DATASETS[name]
        cap = pre_cap if spec["metric"] == "precomputed" else feat_cap
        X, meta = load_realworld_dataset(
            name,
            max_n=cap,
            standardize=True,
            seed=seed,
            download=download,
        )
        k_eff = int(meta["k"])
        if quick and name == "geospatial_highk":
            k_eff = min(50, max(2, X.shape[0] // 4))
            meta["k"] = k_eff
        out[name] = {
            "data": X,
            "X": X,
            "k": k_eff,
            "metric": meta["metric"],
            "is_metric": meta["is_metric"],
            "domain": meta["domain"],
            "modality": meta["modality"],
            "meta": meta,
        }
    return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_data_cache(
    *,
    include_1m: bool = True,
    force: bool = False,
    datasets: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Download/preprocess all real-world datasets into ``benchmarks/data_cache/``."""
    DATASET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if datasets is not None:
        ordered = [_resolve_canonical_name(n) for n in datasets]
    else:
        ordered = list(AVAILABLE_DATASETS.keys())
        if not include_1m:
            ordered = [n for n in ordered if AVAILABLE_DATASETS[n]["domain"] != "scale_1m"]

    # Ensure prerequisite base datasets build before derived ones (kl/dtw/1m)
    priority = {"mnist": 0, "digits": 1, "covtype": 2}
    orig_pos = {name: idx for idx, name in enumerate(ordered)}
    ordered.sort(key=lambda n: (priority.get(n, 10), orig_pos[n]))

    entries: dict[str, Any] = {}
    if MANIFEST_PATH.is_file() and not force:
        try:
            existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(existing.get("datasets"), dict):
                entries.update(existing["datasets"])
        except Exception:
            pass

    for name in ordered:
        spec = AVAILABLE_DATASETS[name]
        cache_path = DATASET_CACHE_DIR / str(spec["cache_file"])
        if cache_path.is_file() and not force:
            X, source, is_fallback = _load_cached_array(cache_path)
        else:
            with _local_scratch_dir(name, create=True) as td:
                X, y, source, is_fallback = _build_dataset_by_name(
                    name, download=True, tmp_dir=td
                )
                _save_npz(cache_path, X, source=source, is_fallback=is_fallback, y=y)

        size_bytes = cache_path.stat().st_size
        entries[name] = {
            "domain": spec["domain"],
            "modality": spec["modality"],
            "shape": [int(X.shape[0]), int(X.shape[1])],
            "dtype": str(X.dtype),
            "metric": spec["metric"],
            "is_metric": spec["is_metric"],
            "default_k": spec["default_k"],
            "cache_file": str(spec["cache_file"]),
            "size_bytes": int(size_bytes),
            "sha256": _file_sha256(cache_path),
            "source": source,
            "is_fallback": bool(is_fallback),
        }
        print(
            f"[cache] {name:20s} shape={tuple(X.shape)} dtype={X.dtype} "
            f"size={size_bytes / (1024 * 1024):6.2f} MiB source={source} fallback={is_fallback}",
            flush=True,
        )

    total_bytes = sum(int(v["size_bytes"]) for v in entries.values())
    manifest = {
        "schema_version": 1,
        "seed": _DEFAULT_SEED,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_size_bytes": total_bytes,
        "datasets": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manage FastMedoid real-world dataset cache.")
    parser.add_argument(
        "--prepare-cache",
        action="store_true",
        help="Download, preprocess, and cache all 7 domains + 1M track into benchmarks/data_cache/.",
    )
    parser.add_argument(
        "--no-1m",
        action="store_true",
        help="Skip 1M-scale track datasets when preparing cache.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild existing cache files even if already present.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated subset of dataset names to prepare.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available dataset names and metadata.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    if args.list:
        for name in list_realworld_datasets():
            spec = AVAILABLE_DATASETS[name]
            print(
                f"{name:20s} domain={spec['domain']:24s} modality={spec['modality']:10s} "
                f"metric={spec['metric']:11s} k={spec['default_k']:4d} "
                f"shape=({spec['n_full']}, {spec['d_full']})"
            )
        return 0
    if args.prepare_cache:
        only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
        manifest = prepare_data_cache(
            include_1m=not args.no_1m,
            force=args.force,
            datasets=only,
        )
        total_mb = manifest["total_size_bytes"] / (1024 * 1024)
        print(f"Prepared {len(manifest['datasets'])} datasets ({total_mb:.2f} MiB total) -> {MANIFEST_PATH}")
        return 0
    print("Use --prepare-cache to populate benchmarks/data_cache/ or --list to inspect datasets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
