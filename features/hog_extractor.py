"""
HOG (Histogram of Oriented Gradients) Feature Extractor.

HOG features capture edge and gradient structure - useful for object recognition.
"""

import numpy as np
from skimage.feature import hog
from skimage.color import rgb2gray
from skimage.transform import resize
from typing import Optional, Tuple
from tqdm import tqdm


class HOGExtractor:
    """
    Extract HOG features from images.
    
    Parameters
    ----------
    orientations : int
        Number of orientation bins for the histogram
    pixels_per_cell : Tuple[int, int]
        Size of cells in pixels
    cells_per_block : Tuple[int, int]
        Number of cells per block
    target_size : Tuple[int, int]
        Resize images to this size before extraction
    """
    
    def __init__(
        self,
        orientations: int = 9,
        pixels_per_cell: Tuple[int, int] = (8, 8),
        cells_per_block: Tuple[int, int] = (2, 2),
        target_size: Tuple[int, int] = (32, 32)
    ):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block
        self.target_size = target_size
        self._feature_dim = None
        
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Convert to grayscale and resize if needed."""
        # Handle different input shapes
        if image.ndim == 3:
            if image.shape[2] == 3:
                image = rgb2gray(image)
            elif image.shape[2] == 1:
                image = image.squeeze()
            elif image.shape[0] == 3:  # CHW format
                image = rgb2gray(np.transpose(image, (1, 2, 0)))
            elif image.shape[0] == 1:  # CHW format, grayscale
                image = image.squeeze()
        
        # Resize if needed
        if image.shape != self.target_size:
            image = resize(image, self.target_size, anti_aliasing=True)
        
        return image
    
    def extract_single(self, image: np.ndarray) -> np.ndarray:
        """Extract HOG features from a single image."""
        image = self._preprocess_image(image)
        
        features = hog(
            image,
            orientations=self.orientations,
            pixels_per_cell=self.pixels_per_cell,
            cells_per_block=self.cells_per_block,
            feature_vector=True
        )
        
        return features
    
    def extract(self, images: np.ndarray, verbose: bool = True) -> np.ndarray:
        """
        Extract HOG features from multiple images.
        
        Parameters
        ----------
        images : np.ndarray
            Array of images, shape (n_samples, height, width) or (n_samples, height, width, channels)
        verbose : bool
            Show progress bar
            
        Returns
        -------
        features : np.ndarray
            HOG features, shape (n_samples, n_features)
        """
        features_list = []
        
        iterator = tqdm(images, desc="Extracting HOG features") if verbose else images
        
        for image in iterator:
            features = self.extract_single(image)
            features_list.append(features)
        
        features_array = np.array(features_list)
        self._feature_dim = features_array.shape[1]
        
        return features_array
    
    @property
    def feature_dim(self) -> Optional[int]:
        """Return feature dimensionality (available after extraction)."""
        return self._feature_dim
    
    def __repr__(self) -> str:
        return (f"HOGExtractor(orientations={self.orientations}, "
                f"pixels_per_cell={self.pixels_per_cell}, "
                f"cells_per_block={self.cells_per_block})")
