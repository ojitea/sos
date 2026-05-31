"""
CNN Architecture with Configurable Hyperparameters.

This module provides a flexible CNN that can be configured by CSO to find
optimal hyperparameters for facial expression recognition.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple, List, Optional
import numpy as np
from tqdm import tqdm


def _configure_backend():
    """Enable fast math paths on CUDA (TF32 + cuDNN autotuning).

    These are no-ops on CPU/MPS. cuDNN benchmark autotunes conv kernels for the
    fixed 48x48 input size used throughout, which is a sizeable speedup when the
    same shapes are seen repeatedly (exactly the CSO inner loop).
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


_configure_backend()


def set_seed(seed: int = 42):
    """Seed Python, NumPy and torch RNGs for reproducible training."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
        device: str = 'auto',
        use_amp: bool = True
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

        # Mixed precision. On CUDA (e.g. H100) bf16 autocast is a large, nearly
        # free speedup with no loss scaler needed. Disabled off-CUDA.
        self.use_amp = use_amp and self.device.type == 'cuda'
        self.amp_dtype = torch.bfloat16
        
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
    
    def _to_device(self, X, y):
        """Move a whole numpy split onto the training device once.

        The datasets here are small (FER2013 train is ~260 MB) so the entire
        split fits in GPU memory. Transferring once and indexing on-device for
        every batch/epoch removes the per-batch host->device copies that
        dominated the old DataLoader path -- the key win when CSO trains many
        models on the same data.
        """
        X_tensor = torch.as_tensor(np.asarray(X), dtype=torch.float32).to(self.device)
        y_tensor = torch.as_tensor(np.asarray(y), dtype=torch.long).to(self.device)
        return X_tensor, y_tensor
    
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
        X_tr, y_tr = self._to_device(X_train, y_train)
        X_va, y_va = self._to_device(X_val, y_val)
        n_train = X_tr.size(0)

        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None

        epoch_iter = range(self.epochs)
        if verbose:
            epoch_iter = tqdm(epoch_iter, desc="Training", unit="epoch")

        for epoch in epoch_iter:
            # Training phase -- shuffle indices on-device, slice batches.
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            n_batches = 0
            perm = torch.randperm(n_train, device=self.device)

            for start in range(0, n_train, self.batch_size):
                idx = perm[start:start + self.batch_size]
                X_batch, y_batch = X_tr[idx], y_tr[idx]

                self.optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type,
                                     dtype=self.amp_dtype,
                                     enabled=self.use_amp):
                    outputs = self.model(X_batch)
                    loss = self.criterion(outputs, y_batch)
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item()
                n_batches += 1
                train_correct += outputs.argmax(1).eq(y_batch).sum().item()

            train_loss /= max(n_batches, 1)
            train_acc = train_correct / n_train

            # Validation phase (batched, no grad).
            val_loss, val_acc = self._evaluate_split(X_va, y_va)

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

            # Early stopping check. Clone+detach to CPU so the snapshot is a
            # true copy -- state_dict().copy() is shallow and its tensors keep
            # mutating as training continues, silently corrupting "best".
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.model.state_dict().items()
                }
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
    
    @torch.no_grad()
    def _evaluate_split(self, X_tensor: torch.Tensor, y_tensor: torch.Tensor):
        """Return (mean_loss, accuracy) over an on-device split, batched."""
        self.model.eval()
        n = X_tensor.size(0)
        total_loss = 0.0
        n_batches = 0
        correct = 0
        for start in range(0, n, self.batch_size):
            X_batch = X_tensor[start:start + self.batch_size]
            y_batch = y_tensor[start:start + self.batch_size]
            with torch.autocast(device_type=self.device.type,
                                 dtype=self.amp_dtype,
                                 enabled=self.use_amp):
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
            total_loss += loss.item()
            n_batches += 1
            correct += outputs.argmax(1).eq(y_batch).sum().item()
        return total_loss / max(n_batches, 1), correct / max(n, 1)

    @torch.no_grad()
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """Evaluate model on test set (batched to bound peak memory)."""
        self.model.eval()
        X_tensor, y_tensor = self._to_device(X_test, y_test)

        preds = []
        for start in range(0, X_tensor.size(0), self.batch_size):
            X_batch = X_tensor[start:start + self.batch_size]
            with torch.autocast(device_type=self.device.type,
                                 dtype=self.amp_dtype,
                                 enabled=self.use_amp):
                outputs = self.model(X_batch)
            preds.append(outputs.argmax(1))
        predicted = torch.cat(preds)
        accuracy = predicted.eq(y_tensor).sum().item() / max(len(y_test), 1)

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
