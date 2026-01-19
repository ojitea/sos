"""
CNN Architecture with Configurable Hyperparameters.

This module provides a flexible CNN that can be configured by CSO to find
optimal hyperparameters for facial expression recognition.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, Tuple, List, Optional
import numpy as np
from tqdm import tqdm


class ConfigurableCNN(nn.Module):
    """
    A CNN with configurable hyperparameters for optimization.
    
    Hyperparameters that can be tuned:
    - n_conv_layers: Number of convolutional layers (1-4)
    - n_filters: Number of filters in first conv layer (doubles each layer)
    - kernel_size: Convolution kernel size (3 or 5)
    - n_dense_layers: Number of dense layers (1-3)
    - dense_size: Size of first dense layer (halves each layer)
    - dropout_rate: Dropout probability (0.0-0.5)
    """
    
    def __init__(
        self,
        input_size: Tuple[int, int] = (48, 48),
        n_classes: int = 7,
        n_conv_layers: int = 2,
        n_filters: int = 32,
        kernel_size: int = 3,
        n_dense_layers: int = 2,
        dense_size: int = 128,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        
        self.input_size = input_size
        self.n_classes = n_classes
        
        # Build convolutional layers
        conv_layers = []
        in_channels = 1  # Grayscale
        current_filters = n_filters
        
        for i in range(n_conv_layers):
            conv_layers.extend([
                nn.Conv2d(in_channels, current_filters, kernel_size, padding=kernel_size//2),
                nn.BatchNorm2d(current_filters),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Dropout2d(dropout_rate * 0.5)  # Less dropout in conv layers
            ])
            in_channels = current_filters
            current_filters = min(current_filters * 2, 256)  # Cap at 256
        
        self.conv_layers = nn.Sequential(*conv_layers)
        
        # Calculate feature size after convolutions
        with torch.no_grad():
            dummy = torch.zeros(1, 1, *input_size)
            conv_out = self.conv_layers(dummy)
            self.flat_features = conv_out.view(1, -1).size(1)
        
        # Build dense layers
        dense_layers = []
        in_features = self.flat_features
        current_size = dense_size
        
        for i in range(n_dense_layers):
            dense_layers.extend([
                nn.Linear(in_features, current_size),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)
            ])
            in_features = current_size
            current_size = max(current_size // 2, 32)  # Minimum 32
        
        # Final classification layer
        dense_layers.append(nn.Linear(in_features, n_classes))
        
        self.dense_layers = nn.Sequential(*dense_layers)
    
    def forward(self, x):
        # Ensure input has channel dimension
        if x.dim() == 3:
            x = x.unsqueeze(1)
        
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.dense_layers(x)
        return x
    
    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CNNTrainer:
    """
    Trainer for CNN with early stopping and validation.
    
    Hyperparameters that can be tuned:
    - learning_rate: Optimizer learning rate (1e-5 to 1e-2)
    - batch_size: Training batch size (16-128)
    - weight_decay: L2 regularization (1e-6 to 1e-3)
    """
    
    def __init__(
        self,
        model: ConfigurableCNN,
        learning_rate: float = 0.001,
        batch_size: int = 64,
        weight_decay: float = 1e-4,
        epochs: int = 30,
        patience: int = 5,
        device: str = 'auto'
    ):
        self.model = model
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        
        # Set device (prefer GPU: CUDA > MPS > CPU)
        if device == 'auto':
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        
        # Optimizer and loss
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=3
        )
        
        # Training history
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    def _prepare_data(self, X, y):
        """Convert numpy arrays to DataLoader."""
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.LongTensor(y)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        return loader
    
    def train(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        verbose: bool = True
    ) -> Dict:
        """
        Train the model with early stopping.
        
        Returns
        -------
        Dict with best validation accuracy and training history
        """
        train_loader = self._prepare_data(X_train, y_train)
        val_loader = self._prepare_data(X_val, y_val)
        
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None
        
        epoch_iter = range(self.epochs)
        if verbose:
            epoch_iter = tqdm(epoch_iter, desc="Training", unit="epoch")
        
        for epoch in epoch_iter:
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += y_batch.size(0)
                train_correct += predicted.eq(y_batch).sum().item()
            
            train_loss /= len(train_loader)
            train_acc = train_correct / train_total
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    
                    outputs = self.model(X_batch)
                    loss = self.criterion(outputs, y_batch)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += y_batch.size(0)
                    val_correct += predicted.eq(y_batch).sum().item()
            
            val_loss /= len(val_loader)
            val_acc = val_correct / val_total
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Update learning rate
            self.scheduler.step(val_acc)
            
            # Update progress bar
            if verbose:
                epoch_iter.set_postfix({
                    'train_acc': f'{train_acc:.4f}',
                    'val_acc': f'{val_acc:.4f}'
                })
            
            # Early stopping check
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    if verbose:
                        print(f"\nEarly stopping at epoch {epoch + 1}")
                    break
        
        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        return {
            'best_val_acc': best_val_acc,
            'final_train_acc': train_acc,
            'epochs_trained': epoch + 1,
            'history': self.history
        }
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate model on test set."""
        self.model.eval()
        
        X_tensor = torch.FloatTensor(X_test).to(self.device)
        y_tensor = torch.LongTensor(y_test).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
            _, predicted = outputs.max(1)
            
            accuracy = predicted.eq(y_tensor).sum().item() / len(y_test)
            
            # Per-class accuracy
            per_class_correct = {}
            per_class_total = {}
            
            for true, pred in zip(y_test, predicted.cpu().numpy()):
                if true not in per_class_total:
                    per_class_total[true] = 0
                    per_class_correct[true] = 0
                per_class_total[true] += 1
                if true == pred:
                    per_class_correct[true] += 1
        
        return {
            'accuracy': accuracy,
            'predictions': predicted.cpu().numpy()
        }


def create_cnn_from_params(params: Dict, input_size=(48, 48), n_classes=7) -> Tuple[ConfigurableCNN, CNNTrainer]:
    """
    Create CNN and trainer from hyperparameter dictionary.
    
    Expected params:
    - n_conv_layers: int (1-4)
    - n_filters: int (16-128)
    - kernel_size: int (3 or 5)
    - n_dense_layers: int (1-3)
    - dense_size: int (64-512)
    - dropout_rate: float (0.0-0.5)
    - learning_rate: float (1e-5 to 1e-2)
    - batch_size: int (16-128)
    - weight_decay: float (1e-6 to 1e-3)
    """
    # Create model
    model = ConfigurableCNN(
        input_size=input_size,
        n_classes=n_classes,
        n_conv_layers=int(params['n_conv_layers']),
        n_filters=int(params['n_filters']),
        kernel_size=int(params['kernel_size']),
        n_dense_layers=int(params['n_dense_layers']),
        dense_size=int(params['dense_size']),
        dropout_rate=params['dropout_rate']
    )
    
    # Create trainer
    trainer = CNNTrainer(
        model=model,
        learning_rate=params['learning_rate'],
        batch_size=int(params['batch_size']),
        weight_decay=params['weight_decay'],
        epochs=30,  # Fixed, use early stopping
        patience=5
    )
    
    return model, trainer
