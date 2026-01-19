"""
PCA (Principal Component Analysis) Dimensionality Reducer.

Used to reduce HOG feature dimensions while preserving variance.
"""

import numpy as np
from sklearn.decomposition import PCA
from typing import Optional


class PCAReducer:
    """
    PCA-based dimensionality reduction.
    
    Parameters
    ----------
    n_components : int or float
        Number of components to keep. If float (0-1), keep that fraction of variance.
    random_state : int
        Random seed for reproducibility
    """
    
    def __init__(
        self,
        n_components: int = 50,
        random_state: int = 42
    ):
        self.n_components = n_components
        self.random_state = random_state
        self.pca = None
        self._is_fitted = False
        
    def fit(self, X: np.ndarray) -> 'PCAReducer':
        """
        Fit PCA on the data.
        
        Parameters
        ----------
        X : np.ndarray
            Features, shape (n_samples, n_features)
            
        Returns
        -------
        self
        """
        # Adjust n_components if it's larger than available dimensions
        n_components = min(self.n_components, X.shape[0], X.shape[1])
        
        self.pca = PCA(n_components=n_components, random_state=self.random_state)
        self.pca.fit(X)
        self._is_fitted = True
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform features using fitted PCA.
        
        Parameters
        ----------
        X : np.ndarray
            Features, shape (n_samples, n_features)
            
        Returns
        -------
        X_reduced : np.ndarray
            Reduced features, shape (n_samples, n_components)
        """
        if not self._is_fitted:
            raise ValueError("PCA not fitted yet. Call fit() first.")
        
        return self.pca.transform(X)
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit PCA and transform in one step."""
        self.fit(X)
        return self.transform(X)
    
    @property
    def explained_variance_ratio(self) -> Optional[np.ndarray]:
        """Return explained variance ratio for each component."""
        if not self._is_fitted:
            return None
        return self.pca.explained_variance_ratio_
    
    @property
    def total_variance_explained(self) -> Optional[float]:
        """Return total variance explained by all components."""
        if not self._is_fitted:
            return None
        return np.sum(self.pca.explained_variance_ratio_)
    
    @property
    def n_components_(self) -> Optional[int]:
        """Return actual number of components."""
        if not self._is_fitted:
            return None
        return self.pca.n_components_
    
    def __repr__(self) -> str:
        fitted_str = f", fitted={self._is_fitted}"
        if self._is_fitted:
            fitted_str += f", variance_explained={self.total_variance_explained:.2%}"
        return f"PCAReducer(n_components={self.n_components}{fitted_str})"
