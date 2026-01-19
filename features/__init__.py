"""Feature extraction methods: HOG, HOG+PCA, CNN embeddings."""
from .hog_extractor import HOGExtractor
from .pca_reducer import PCAReducer
from .cnn_embeddings import CNNEmbedder

__all__ = ['HOGExtractor', 'PCAReducer', 'CNNEmbedder']
