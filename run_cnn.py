"""
CSO for CNN Hyperparameter Optimization.

Uses Cat Swarm Optimization to find optimal CNN architecture and training
hyperparameters for facial expression recognition.

Hyperparameters optimized:
- Architecture: n_conv_layers, n_filters, kernel_size, n_dense_layers, dense_size
- Training: learning_rate, batch_size, dropout_rate, weight_decay
"""

import numpy as np
import argparse
import time
import os
import json
from datetime import datetime
from typing import Dict, Callable
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from data import DataLoader
from models import create_cnn_from_params, set_seed
from cso import CatSwarmOptimizer


# ============================================================================
# CNN HYPERPARAMETER SPACE
# ============================================================================

# Hyperparameters to optimize with their bounds and types
CNN_PARAM_SPACE = {
    # Architecture hyperparameters
    'n_conv_layers': (1, 4, 'int'),       # Number of conv layers
    'n_filters': (16, 64, 'int'),         # Filters in first layer (doubles each layer)
    'kernel_size': (3, 5, 'int'),         # Kernel size (3 or 5)
    'n_dense_layers': (1, 3, 'int'),      # Number of dense layers
    'dense_size': (64, 256, 'int'),       # First dense layer size
    
    # Training hyperparameters
    'dropout_rate': (0.1, 0.5, 'float'),  # Dropout probability
    'learning_rate': (1e-4, 1e-2, 'log'), # Learning rate (log scale)
    'batch_size': (32, 128, 'int'),       # Batch size
    'weight_decay': (1e-5, 1e-3, 'log'),  # L2 regularization (log scale)
}


# ============================================================================
# CNN OBJECTIVE FUNCTION
# ============================================================================

def create_cnn_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_size: tuple = (48, 48),
    n_classes: int = 7,
    max_epochs: int = 15,  # Fewer epochs for faster evaluation
    verbose: bool = False
) -> Callable:
    """
    Create objective function for CNN hyperparameter optimization.
    
    Returns a function that takes hyperparameters and returns validation accuracy.
    """
    
    eval_count = [0]
    best_so_far = [0.0]
    pbar = [None]
    cache = {}  # decoded-params -> val_acc, skips retraining identical configs

    def _cache_key(params: Dict):
        # CSO explores continuous space but params decode to discrete configs;
        # many distinct positions map to the same architecture. Round floats so
        # near-identical configs hit the cache instead of retraining.
        key = []
        for name in sorted(params):
            v = params[name]
            key.append((name, round(float(v), 6) if isinstance(v, float) else v))
        return tuple(key)

    def objective(params: Dict) -> float:
        """Train CNN with given hyperparameters and return validation accuracy."""
        eval_count[0] += 1

        key = _cache_key(params)
        if key in cache:
            val_acc = cache[key]
            if pbar[0] is not None:
                pbar[0].update(1)
                pbar[0].set_postfix({'best': f'{best_so_far[0]:.4f}',
                                     'current': f'{val_acc:.4f} (cached)'})
            return val_acc

        try:
            # Create model and trainer
            model, trainer = create_cnn_from_params(
                params, 
                input_size=input_size, 
                n_classes=n_classes
            )
            
            # Reduce epochs for faster evaluation
            trainer.epochs = max_epochs
            trainer.patience = 3  # Quick early stopping
            
            # Train
            result = trainer.train(X_train, y_train, X_val, y_val, verbose=False)
            val_acc = result['best_val_acc']
            cache[key] = val_acc

            # Update progress
            if val_acc > best_so_far[0]:
                best_so_far[0] = val_acc
            
            if pbar[0] is not None:
                pbar[0].update(1)
                pbar[0].set_postfix({
                    'best': f'{best_so_far[0]:.4f}',
                    'current': f'{val_acc:.4f}',
                    'params': model.count_parameters()
                })
            
            if verbose:
                print(f"  Eval {eval_count[0]}: val_acc={val_acc:.4f}, params={model.count_parameters():,}")
            
            return val_acc
            
        except Exception as e:
            # If model fails (e.g., too many layers for input size), return 0
            if verbose:
                print(f"  Eval {eval_count[0]}: FAILED - {e}")
            
            if pbar[0] is not None:
                pbar[0].update(1)
            
            return 0.0
    
    # Attach helpers
    objective.set_pbar = lambda pb: pbar.__setitem__(0, pb)
    objective.get_eval_count = lambda: eval_count[0]
    objective.get_best = lambda: best_so_far[0]
    
    return objective


# ============================================================================
# MAIN EXPERIMENT
# ============================================================================

def run_cnn_optimization(
    dataset: str = 'fer2013',
    samples: int = None,
    classes: str = None,
    n_iterations: int = 20,
    n_cats: int = 8,
    verbose: bool = True
):
    """
    Run CSO optimization for CNN hyperparameters.
    
    Parameters
    ----------
    dataset : str
        Dataset to use
    samples : int, optional
        Number of training samples (exact count)
    classes : str, optional
        Comma-separated list of classes to use (e.g., "happy,sad")
    n_iterations : int
        CSO iterations
    n_cats : int
        Number of cats in swarm (fewer = faster)
    verbose : bool
        Print progress
    """
    
    set_seed(42)  # reproducible weight init / shuffling across runs

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f'./results/cnn_cso_{timestamp}'
    os.makedirs(output_dir, exist_ok=True)
    start_time = time.time()
    
    # FER2013 class mapping
    FER_CLASSES = {
        'angry': 0, 'disgust': 1, 'fear': 2, 'happy': 3,
        'neutral': 4, 'sad': 5, 'surprise': 6
    }
    FER_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    # Parse class selection
    selected_classes = None
    class_names = None
    if classes:
        selected_classes = []
        class_names = []
        for c in classes.split(','):
            c = c.strip().lower()
            if c.isdigit():
                selected_classes.append(int(c))
                class_names.append(FER_NAMES[int(c)])
            elif c in FER_CLASSES:
                selected_classes.append(FER_CLASSES[c])
                class_names.append(c)
            else:
                raise ValueError(f"Unknown class: {c}. Use: {list(FER_CLASSES.keys())}")
    
    # Determine sample size description
    if classes:
        sample_desc = f"ALL samples from classes: {', '.join(class_names)}"
    elif samples:
        sample_desc = f"{samples}"
    else:
        sample_desc = "FULL DATASET"
    
    # Header
    print("\n" + "="*70)
    print("🐱 CSO for CNN Hyperparameter Optimization")
    print("="*70)
    print(f"Dataset: {dataset.upper()}")
    print(f"Samples: {sample_desc}")
    print(f"CSO: {n_cats} cats, {n_iterations} iterations")
    print(f"\nHyperparameters being optimized:")
    print("  Architecture: n_conv_layers, n_filters, kernel_size, n_dense_layers, dense_size")
    print("  Training: learning_rate, batch_size, dropout_rate, weight_decay")
    print("="*70 + "\n")
    
    # Load data
    print("[1/4] Loading data...")
    
    # Load full dataset first if we need to filter classes
    loader = DataLoader(dataset=dataset, subset_size=None if selected_classes else samples)
    X_train, y_train, X_test, y_test = loader.load()
    
    # Filter to selected classes
    if selected_classes:
        print(f"Filtering to classes: {class_names} (IDs: {selected_classes})")
        
        # Create mask for selected classes
        train_mask = np.isin(y_train, selected_classes)
        test_mask = np.isin(y_test, selected_classes)
        
        X_train = X_train[train_mask]
        y_train = y_train[train_mask]
        X_test = X_test[test_mask]
        y_test = y_test[test_mask]
        
        # Remap labels to 0, 1, 2, ... (continuous)
        label_map = {old: new for new, old in enumerate(selected_classes)}
        y_train = np.array([label_map[y] for y in y_train])
        y_test = np.array([label_map[y] for y in y_test])
        
        print(f"After filtering: {len(X_train)} train, {len(X_test)} test")
    
    # Determine input size and classes
    input_size = X_train[0].shape
    if len(input_size) == 3:
        input_size = input_size[:2]  # Remove channel dim for HWC
    n_classes = len(np.unique(y_train))
    
    print(f"✓ Train: {len(X_train)}, Test: {len(X_test)}")
    print(f"✓ Input size: {input_size}, Classes: {n_classes}")
    
    # Split training into train/val
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    print(f"✓ Split: {len(X_tr)} train, {len(X_val)} validation\n")
    
    # Create objective function
    print("[2/4] Setting up CNN objective function...")
    # Fewer epochs for MNIST (converges fast), more for harder datasets
    eval_epochs = 8 if dataset == 'mnist' else 15
    
    objective = create_cnn_objective(
        X_tr, y_tr, X_val, y_val,
        input_size=input_size,
        n_classes=n_classes,
        max_epochs=eval_epochs,
        verbose=False
    )
    print("✓ Objective ready\n")
    
    # Setup CSO
    print("[3/4] Running Cat Swarm Optimization...")
    print(f"Searching for optimal CNN architecture and training hyperparameters...")
    
    # Convert param space to CSO format
    bounds = []
    param_names = list(CNN_PARAM_SPACE.keys())
    
    for name, (low, high, ptype) in CNN_PARAM_SPACE.items():
        if ptype == 'log':
            bounds.append((np.log10(low), np.log10(high)))
        else:
            bounds.append((low, high))
    
    # Estimate evaluations
    est_evals = n_cats * n_iterations * 2  # Rough estimate
    
    print(f"\nCSO Configuration:")
    print(f"  Cats: {n_cats}")
    print(f"  Iterations: {n_iterations}")
    print(f"  Estimated evaluations: ~{est_evals}")
    print(f"  Each evaluation: ~15-30 seconds (CNN training)")
    print(f"  Estimated time: {est_evals * 20 / 60:.0f}-{est_evals * 30 / 60:.0f} minutes\n")
    
    # Run CSO
    cso = CatSwarmOptimizer(
        n_cats=n_cats,
        n_iterations=n_iterations,
        bounds=bounds,
        mixture_ratio=0.7,
        smp=3,
        srd=0.3,
        seed=42
    )
    
    # Wrapper to convert array to params dict
    def cso_objective(position):
        params = {}
        for i, name in enumerate(param_names):
            low, high, ptype = CNN_PARAM_SPACE[name]
            value = position[i]
            
            if ptype == 'log':
                value = 10 ** value
            elif ptype == 'int':
                value = int(round(value))
            
            params[name] = value
        
        return objective(params)
    
    with tqdm(total=est_evals, desc="CSO", unit="eval") as pbar:
        objective.set_pbar(pbar)
        
        best_position, best_fitness, convergence = cso.optimize(
            fitness_func=cso_objective,
            minimize=False,  # Maximize accuracy
            verbose=False
        )
    
    # Decode best parameters
    best_params = {}
    for i, name in enumerate(param_names):
        low, high, ptype = CNN_PARAM_SPACE[name]
        value = best_position[i]
        
        if ptype == 'log':
            value = 10 ** value
        elif ptype == 'int':
            value = int(round(value))
        
        best_params[name] = value
    
    print(f"\n✓ Best validation accuracy: {best_fitness:.4f}")
    print(f"✓ Total evaluations: {cso.get_n_evaluations()}")
    
    # Final training with best params
    print("\n[4/4] Final training with best hyperparameters...")
    print(f"\nBest Architecture:")
    print(f"  Conv layers: {best_params['n_conv_layers']}")
    print(f"  Filters: {best_params['n_filters']} (doubles each layer)")
    print(f"  Kernel size: {best_params['kernel_size']}x{best_params['kernel_size']}")
    print(f"  Dense layers: {best_params['n_dense_layers']}")
    print(f"  Dense size: {best_params['dense_size']}")
    
    print(f"\nBest Training Params:")
    print(f"  Learning rate: {best_params['learning_rate']:.6f}")
    print(f"  Batch size: {best_params['batch_size']}")
    print(f"  Dropout: {best_params['dropout_rate']:.2f}")
    print(f"  Weight decay: {best_params['weight_decay']:.6f}")
    
    # Train final model with more epochs
    print(f"\nTraining final model (30 epochs)...")
    model, trainer = create_cnn_from_params(best_params, input_size, n_classes)
    trainer.epochs = 30
    trainer.patience = 7
    
    final_result = trainer.train(X_tr, y_tr, X_val, y_val, verbose=True)
    
    # Test evaluation
    print("\nEvaluating on test set...")
    test_result = trainer.evaluate(X_test, y_test)
    
    total_time = time.time() - start_time
    
    # Save results
    results = {
        'config': {
            'dataset': dataset,
            'samples': samples,
            'n_iterations': n_iterations,
            'n_cats': n_cats,
            'timestamp': timestamp
        },
        'best_params': {k: float(v) if isinstance(v, (np.floating, float)) else int(v) 
                       for k, v in best_params.items()},
        'results': {
            'val_accuracy': final_result['best_val_acc'],
            'test_accuracy': test_result['accuracy'],
            'epochs_trained': final_result['epochs_trained'],
            'model_parameters': model.count_parameters(),
            'total_cso_evaluations': cso.get_n_evaluations(),
            'total_time_minutes': total_time / 60
        },
        'convergence': [float(c) for c in convergence]
    }
    
    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save best model
    import torch
    torch.save(model.state_dict(), os.path.join(output_dir, 'best_model.pth'))
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"\n🏆 Best CNN Found by CSO:")
    print(f"   Validation Accuracy: {final_result['best_val_acc']:.2%}")
    print(f"   Test Accuracy: {test_result['accuracy']:.2%}")
    print(f"   Model Parameters: {model.count_parameters():,}")
    print(f"   Epochs Trained: {final_result['epochs_trained']}")
    
    print(f"\n📊 Search Statistics:")
    print(f"   Total Evaluations: {cso.get_n_evaluations()}")
    print(f"   Total Time: {total_time/60:.1f} minutes")
    
    print(f"\n📁 Results saved to: {output_dir}")
    print("="*70 + "\n")
    
    return results


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='CSO for CNN Hyperparameter Optimization',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test (30-45 min)
  python run_cnn.py --mode fast
  
  # Normal search (1-2 hours)
  python run_cnn.py --mode normal
  
  # Thorough search (3-4 hours)
  python run_cnn.py --mode full
  
  # Custom configuration
  python run_cnn.py --samples 5000 --iterations 30 --cats 10
        """
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='normal',
        choices=['fast', 'normal', 'full'],
        help='Search mode: fast (~30min), normal (~1-2h), full (~3-4h)'
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        default='fer2013',
        choices=['fer2013', 'cifar10', 'mnist']
    )
    
    parser.add_argument('--samples', type=int, default=None, 
                        help='Exact number of training samples')
    parser.add_argument('--classes', type=str, default=None,
                        help='Subset of classes to use, e.g. "happy,sad" or "0,3" (FER2013: angry,disgust,fear,happy,neutral,sad,surprise)')
    parser.add_argument('--iterations', type=int, default=None)
    parser.add_argument('--cats', type=int, default=None)
    parser.add_argument('--quiet', action='store_true')
    
    args = parser.parse_args()
    
    # Mode configurations
    modes = {
        'fast': {'samples': 2000, 'iterations': 10, 'cats': 5},      # ~50 evals
        'normal': {'samples': 5000, 'iterations': 15, 'cats': 6},    # ~90 evals
        'full': {'samples': None, 'iterations': 15, 'cats': 8}       # ~120 evals, full dataset
    }
    
    config = modes[args.mode].copy()
    
    # Apply custom overrides
    if args.samples:
        config['samples'] = args.samples
    if args.iterations:
        config['iterations'] = args.iterations
    if args.cats:
        config['cats'] = args.cats
    
    run_cnn_optimization(
        dataset=args.dataset,
        samples=config.get('samples'),
        classes=args.classes,
        n_iterations=config['iterations'],
        n_cats=config['cats'],
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
