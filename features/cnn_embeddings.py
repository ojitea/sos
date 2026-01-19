"""
CNN Embeddings Extractor.

Uses a pre-trained CNN (ResNet18) to extract deep features from images.
"""

import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from typing import Optional, Tuple
from tqdm import tqdm


class CNNEmbedder:
    """
    Extract CNN embeddings using a pre-trained network.
    
    Uses ResNet18 by default, extracting features from the penultimate layer.
    
    Parameters
    ----------
    model_name : str
        Pre-trained model to use ('resnet18', 'resnet34', 'resnet50')
    layer : str
        Layer to extract features from ('avgpool' for penultimate, 'fc' for last)
    batch_size : int
        Batch size for processing
    device : str
        Device to use ('cuda', 'cpu', or 'auto')
    """
    
    def __init__(
        self,
        model_name: str = 'resnet18',
        layer: str = 'avgpool',
        batch_size: int = 64,
        device: str = 'auto'
    ):
        self.model_name = model_name
        self.layer = layer
        self.batch_size = batch_size
        
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load pre-trained model
        self.model = self._load_model()
        self.model.eval()
        self.model.to(self.device)
        
        # Preprocessing transform
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        self._feature_dim = None
        
    def _load_model(self) -> nn.Module:
        """Load and modify pre-trained model for feature extraction."""
        if self.model_name == 'resnet18':
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self._feature_dim = 512
        elif self.model_name == 'resnet34':
            model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
            self._feature_dim = 512
        elif self.model_name == 'resnet50':
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            self._feature_dim = 2048
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        # Remove the final fully connected layer to get embeddings
        if self.layer == 'avgpool':
            model.fc = nn.Identity()
        
        return model
    
    def _preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess a single image for the CNN."""
        # Ensure image is in HWC format with 3 channels
        if image.ndim == 2:
            # Grayscale to RGB
            image = np.stack([image] * 3, axis=-1)
        elif image.ndim == 3:
            if image.shape[0] in [1, 3]:  # CHW format
                image = np.transpose(image, (1, 2, 0))
            if image.shape[2] == 1:
                image = np.concatenate([image] * 3, axis=-1)
        
        # Ensure uint8 format for PIL
        if image.dtype == np.float32 or image.dtype == np.float64:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        
        return self.transform(image)
    
    def extract_single(self, image: np.ndarray) -> np.ndarray:
        """Extract CNN embeddings from a single image."""
        tensor = self._preprocess_image(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.model(tensor)
        
        return features.cpu().numpy().flatten()
    
    def extract(self, images: np.ndarray, verbose: bool = True) -> np.ndarray:
        """
        Extract CNN embeddings from multiple images.
        
        Parameters
        ----------
        images : np.ndarray
            Array of images
        verbose : bool
            Show progress bar
            
        Returns
        -------
        features : np.ndarray
            CNN embeddings, shape (n_samples, embedding_dim)
        """
        n_samples = len(images)
        features_list = []
        
        # Process in batches
        n_batches = (n_samples + self.batch_size - 1) // self.batch_size
        
        iterator = range(n_batches)
        if verbose:
            iterator = tqdm(iterator, desc="Extracting CNN embeddings")
        
        for batch_idx in iterator:
            start_idx = batch_idx * self.batch_size
            end_idx = min(start_idx + self.batch_size, n_samples)
            
            batch_images = images[start_idx:end_idx]
            batch_tensors = torch.stack([
                self._preprocess_image(img) for img in batch_images
            ]).to(self.device)
            
            with torch.no_grad():
                batch_features = self.model(batch_tensors)
            
            features_list.append(batch_features.cpu().numpy())
        
        features_array = np.vstack(features_list)
        self._feature_dim = features_array.shape[1]
        
        return features_array
    
    @property
    def feature_dim(self) -> Optional[int]:
        """Return feature dimensionality."""
        return self._feature_dim
    
    def __repr__(self) -> str:
        return (f"CNNEmbedder(model={self.model_name}, layer={self.layer}, "
                f"device={self.device}, feature_dim={self._feature_dim})")
