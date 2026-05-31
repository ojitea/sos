"""
Unified data loading for the Self-Organizing Systems experiments.

Provides a single ``DataLoader`` class with a ``load()`` method returning
``(X_train, y_train, X_test, y_test)`` where:

* ``X`` arrays are ``float32`` normalized to ``[0, 1]``.
* FER2013 / MNIST are grayscale -> shape ``(N, H, W)``.
* CIFAR-10 is RGB -> shape ``(N, H, W, 3)`` (used by the HOG/SVM track).
* ``y`` arrays are ``int64`` class indices.

FER2013 supports BOTH on-disk layouts:

1. A single ``fer2013.csv`` (columns: ``emotion``, ``pixels``, ``Usage``).
2. The Kaggle ``msambare/fer2013`` folder layout::

       <root>/train/<emotion>/*.jpg
       <root>/test/<emotion>/*.jpg

Either way labels follow this project's convention (alphabetical), so class
selection by name in the runners works consistently:

    angry=0, disgust=1, fear=2, happy=3, neutral=4, sad=5, surprise=6
"""

import os
import glob
from typing import Optional, Tuple

import numpy as np


# Project-wide FER2013 label convention (alphabetical emotion order).
FER_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
FER_NAME_TO_ID = {name: i for i, name in enumerate(FER_NAMES)}

# The *original* fer2013.csv encodes emotions in a different order than the
# alphabetical folder layout. Map the CSV's numeric code -> this project's id.
_CSV_CODE_TO_NAME = {
    0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy',
    4: 'sad', 5: 'surprise', 6: 'neutral',
}
_CSV_CODE_TO_ID = {code: FER_NAME_TO_ID[name] for code, name in _CSV_CODE_TO_NAME.items()}


class DataLoader:
    """
    Load and preprocess a dataset for the experiments.

    Parameters
    ----------
    dataset : str
        One of ``'fer2013'``, ``'mnist'``, ``'cifar10'``.
    subset_size : int, optional
        If given, randomly subsample this many *training* examples (and
        ``int(0.2 * subset_size)`` test examples). ``None`` -> full dataset.
    data_dir : str
        Root directory to look for / download datasets into.
    random_state : int
        Seed controlling the subsampling.
    """

    def __init__(
        self,
        dataset: str = 'fer2013',
        subset_size: Optional[int] = None,
        data_dir: str = './data',
        random_state: int = 42,
    ):
        self.dataset = dataset.lower()
        self.subset_size = subset_size
        self.data_dir = data_dir
        self.rng = np.random.RandomState(random_state)

        if self.dataset not in ('fer2013', 'mnist', 'cifar10'):
            raise ValueError(
                f"Unknown dataset '{dataset}'. Use 'fer2013', 'mnist', or 'cifar10'."
            )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def load(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(X_train, y_train, X_test, y_test)``."""
        if self.dataset == 'fer2013':
            X_train, y_train, X_test, y_test = self._load_fer2013()
        elif self.dataset == 'mnist':
            X_train, y_train, X_test, y_test = self._load_torchvision('mnist')
        else:  # cifar10
            X_train, y_train, X_test, y_test = self._load_torchvision('cifar10')

        X_train, y_train = self._maybe_subset(X_train, y_train, self.subset_size)
        if self.subset_size is not None:
            test_n = max(1, int(0.2 * self.subset_size))
            X_test, y_test = self._maybe_subset(X_test, y_test, test_n)

        return X_train, y_train, X_test, y_test

    # ------------------------------------------------------------------ #
    # Subsampling helper
    # ------------------------------------------------------------------ #
    def _maybe_subset(self, X, y, n):
        if n is None or n >= len(X):
            return X, y
        idx = self.rng.choice(len(X), size=n, replace=False)
        return X[idx], y[idx]

    # ------------------------------------------------------------------ #
    # FER2013
    # ------------------------------------------------------------------ #
    def _fer_candidate_paths(self):
        """Return (csv_path or None, folder_root or None)."""
        csv_candidates = [
            os.path.join(self.data_dir, 'fer2013.csv'),
            os.path.join(self.data_dir, 'fer2013', 'fer2013.csv'),
            os.path.join(self.data_dir, 'FER2013', 'fer2013.csv'),
        ]
        csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)

        folder_candidates = [
            os.path.join(self.data_dir, 'fer2013'),
            os.path.join(self.data_dir, 'FER2013'),
            self.data_dir,
        ]
        folder_root = next(
            (p for p in folder_candidates
             if os.path.isdir(os.path.join(p, 'train'))),
            None,
        )
        return csv_path, folder_root

    def _load_fer2013(self):
        csv_path, folder_root = self._fer_candidate_paths()

        if csv_path is not None:
            return self._load_fer2013_csv(csv_path)
        if folder_root is not None:
            return self._load_fer2013_folders(folder_root)

        raise FileNotFoundError(
            "FER2013 not found. Expected either a 'fer2013.csv' or a "
            f"'train/'+'test/' folder layout under '{self.data_dir}'.\n"
            "Run: python download_fer2013.py"
        )

    def _load_fer2013_csv(self, csv_path):
        import pandas as pd

        df = pd.read_csv(csv_path)
        # np.fromstring(text) is deprecated on numpy 2.x; split explicitly.
        pixels = np.array(
            [np.asarray(p.split(), dtype=np.float32) for p in df['pixels']],
            dtype=np.float32,
        )
        X = (pixels / 255.0).reshape(-1, 48, 48)
        y = df['emotion'].map(_CSV_CODE_TO_ID).to_numpy(dtype=np.int64)

        usage = df['Usage'] if 'Usage' in df.columns else None
        if usage is not None:
            train_mask = (usage == 'Training').to_numpy()
            X_train, y_train = X[train_mask], y[train_mask]
            X_test, y_test = X[~train_mask], y[~train_mask]
        else:
            # No split column: 80/20 split.
            split = int(0.8 * len(X))
            X_train, y_train = X[:split], y[:split]
            X_test, y_test = X[split:], y[split:]
        return X_train, y_train, X_test, y_test

    def _load_fer2013_folders(self, root):
        from PIL import Image

        def load_split(split):
            split_dir = os.path.join(root, split)
            images, labels = [], []
            for name in FER_NAMES:
                class_dir = os.path.join(split_dir, name)
                if not os.path.isdir(class_dir):
                    continue
                for fp in glob.glob(os.path.join(class_dir, '*')):
                    img = Image.open(fp).convert('L').resize((48, 48))
                    images.append(np.asarray(img, dtype=np.float32) / 255.0)
                    labels.append(FER_NAME_TO_ID[name])
            if not images:
                raise FileNotFoundError(f"No images found under {split_dir}")
            return np.stack(images), np.array(labels, dtype=np.int64)

        X_train, y_train = load_split('train')
        # Kaggle uses 'test'; some mirrors use 'validation'.
        test_split = 'test' if os.path.isdir(os.path.join(root, 'test')) else 'validation'
        X_test, y_test = load_split(test_split)
        return X_train, y_train, X_test, y_test

    # ------------------------------------------------------------------ #
    # MNIST / CIFAR-10 via torchvision
    # ------------------------------------------------------------------ #
    def _load_torchvision(self, name):
        try:
            from torchvision import datasets
        except ImportError as e:
            raise ImportError(
                f"torchvision is required to load '{name}'. "
                "Install with: pip install torchvision"
            ) from e

        if name == 'mnist':
            train = datasets.MNIST(self.data_dir, train=True, download=True)
            test = datasets.MNIST(self.data_dir, train=False, download=True)
            X_train = train.data.numpy().astype(np.float32) / 255.0  # (N,28,28)
            X_test = test.data.numpy().astype(np.float32) / 255.0
            y_train = train.targets.numpy().astype(np.int64)
            y_test = test.targets.numpy().astype(np.int64)
        else:  # cifar10 -> keep RGB HWC for the HOG/SVM track
            train = datasets.CIFAR10(self.data_dir, train=True, download=True)
            test = datasets.CIFAR10(self.data_dir, train=False, download=True)
            X_train = train.data.astype(np.float32) / 255.0  # (N,32,32,3)
            X_test = test.data.astype(np.float32) / 255.0
            y_train = np.array(train.targets, dtype=np.int64)
            y_test = np.array(test.targets, dtype=np.int64)

        return X_train, y_train, X_test, y_test
