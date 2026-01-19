"""
Main experiment runner for Self-Organizing Systems project.

This script:
1. Loads data (CIFAR-10 or MNIST)
2. Extracts features using HOG, HOG+PCA, and CNN embeddings
3. Optimizes SVM hyperparameters using Grid, Random, Bayesian, and CSO
4. Compares results and generates visualizations
"""

import numpy as np
import argparse
import time
import os
import json
from datetime import datetime
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from typing import Dict, Tuple, Callable

# Local imports
from data import DataLoader
from features import HOGExtractor, PCAReducer, CNNEmbedder
from optimizers import GridSearchOptimizer, RandomSearchOptimizer, BayesianOptimizer, CSOOptimizer
from utils import plot_convergence, plot_comparison, plot_feature_comparison, evaluate_model
from utils.visualization import create_results_table, plot_time_to_best


def create_svm_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = 3
) -> Callable[[Dict], float]:
    """
    Create SVM objective function for hyperparameter optimization.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training labels
    cv_folds : int
        Number of cross-validation folds
        
    Returns
    -------
    objective : Callable
        Function that takes params dict and returns CV accuracy
    """
    def objective(params: Dict) -> float:
        # Create SVM with given parameters
        svm = SVC(
            C=params['C'],
            gamma=params['gamma'],
            kernel='rbf',
            random_state=42
        )
        
        # Cross-validation score
        scores = cross_val_score(svm, X_train, y_train, cv=cv_folds, scoring='accuracy')
        return scores.mean()
    
    return objective


def run_optimizer_comparison(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_iterations: int = 50,
    cv_folds: int = 3,
    verbose: bool = True
) -> Dict[str, Dict]:
    """
    Run all optimizers and compare performance.
    
    Returns
    -------
    results : Dict[str, Dict]
        Results for each optimizer
    """
    # SVM hyperparameter search space
    param_space = {
        'C': (0.01, 100, 'log'),      # Regularization parameter (log scale)
        'gamma': (0.0001, 10, 'log')   # RBF kernel parameter (log scale)
    }
    
    # Create objective function
    objective = create_svm_objective(X_train, y_train, cv_folds)
    
    results = {}
    
    # 1. Grid Search
    if verbose:
        print("\n" + "="*50)
        print("Running Grid Search...")
        print("="*50)
    
    grid_opt = GridSearchOptimizer(param_space, n_points_per_dim=5, random_state=42)
    grid_opt.optimize(objective, maximize=True, verbose=verbose)
    results['Grid Search'] = grid_opt.get_results_summary()
    
    # 2. Random Search
    if verbose:
        print("\n" + "="*50)
        print("Running Random Search...")
        print("="*50)
    
    random_opt = RandomSearchOptimizer(param_space, random_state=42)
    random_opt.optimize(objective, n_iterations=n_iterations, maximize=True, verbose=verbose)
    results['Random Search'] = random_opt.get_results_summary()
    
    # 3. Bayesian Optimization
    if verbose:
        print("\n" + "="*50)
        print("Running Bayesian Optimization...")
        print("="*50)
    
    bayesian_opt = BayesianOptimizer(param_space, n_initial_points=10, random_state=42)
    bayesian_opt.optimize(objective, n_iterations=n_iterations, maximize=True, verbose=verbose)
    results['Bayesian'] = bayesian_opt.get_results_summary()
    
    # 4. Cat Swarm Optimization
    if verbose:
        print("\n" + "="*50)
        print("Running Cat Swarm Optimization...")
        print("="*50)
    
    cso_opt = CSOOptimizer(
        param_space, 
        n_cats=10,           # Fewer cats = fewer evaluations
        mixture_ratio=0.7,   # Less seeking = faster
        smp=3,               # Fewer copies per seeking cat
        srd=0.2,
        random_state=42
    )
    cso_opt.optimize(objective, n_iterations=n_iterations, maximize=True, verbose=verbose)
    results['CSO'] = cso_opt.get_results_summary()
    
    if verbose:
        print(f"Note: CSO performed {cso_opt.n_evaluations} total evaluations "
              f"(~{cso_opt.n_evaluations//n_iterations} per iteration)")
    
    # Evaluate best models on test set
    if verbose:
        print("\n" + "="*50)
        print("Evaluating on Test Set...")
        print("="*50)
    
    for name, data in results.items():
        best_params = data['best_params']
        svm = SVC(C=best_params['C'], gamma=best_params['gamma'], kernel='rbf', random_state=42)
        svm.fit(X_train, y_train)
        y_pred = svm.predict(X_test)
        
        test_metrics = evaluate_model(y_test, y_pred)
        results[name]['test_accuracy'] = test_metrics['accuracy']
        results[name]['test_f1'] = test_metrics['f1_score']
        
        if verbose:
            print(f"{name}: Test Accuracy = {test_metrics['accuracy']:.4f}, "
                  f"CV Accuracy = {data['best_score']:.4f}")
    
    return results


def extract_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    method: str = 'hog',
    pca_components: int = 50,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Extract features from images using specified method.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training images
    X_test : np.ndarray
        Test images
    method : str
        Feature extraction method: 'hog', 'hog_pca', or 'cnn'
    pca_components : int
        Number of PCA components for HOG+PCA
    verbose : bool
        Print progress
        
    Returns
    -------
    X_train_features : np.ndarray
        Training features
    X_test_features : np.ndarray
        Test features
    extraction_time : float
        Time taken for extraction
    """
    start_time = time.time()
    
    if method == 'hog':
        if verbose:
            print("Extracting HOG features...")
        
        extractor = HOGExtractor(
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2)
        )
        X_train_features = extractor.extract(X_train, verbose=verbose)
        X_test_features = extractor.extract(X_test, verbose=verbose)
        
    elif method == 'hog_pca':
        if verbose:
            print("Extracting HOG+PCA features...")
        
        # First extract HOG
        extractor = HOGExtractor(
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2)
        )
        X_train_hog = extractor.extract(X_train, verbose=verbose)
        X_test_hog = extractor.extract(X_test, verbose=verbose)
        
        # Then apply PCA
        if verbose:
            print(f"Applying PCA (n_components={pca_components})...")
        
        pca = PCAReducer(n_components=pca_components)
        X_train_features = pca.fit_transform(X_train_hog)
        X_test_features = pca.transform(X_test_hog)
        
        if verbose:
            print(f"Variance explained: {pca.total_variance_explained:.2%}")
        
    elif method == 'cnn':
        if verbose:
            print("Extracting CNN embeddings...")
        
        embedder = CNNEmbedder(model_name='resnet18', batch_size=64)
        X_train_features = embedder.extract(X_train, verbose=verbose)
        X_test_features = embedder.extract(X_test, verbose=verbose)
        
    else:
        raise ValueError(f"Unknown feature extraction method: {method}")
    
    extraction_time = time.time() - start_time
    
    if verbose:
        print(f"Feature extraction completed in {extraction_time:.2f}s")
        print(f"Feature shape: {X_train_features.shape}")
    
    return X_train_features, X_test_features, extraction_time


def run_full_experiment(
    dataset: str = 'cifar10',
    subset_size: int = 5000,
    n_iterations: int = 50,
    output_dir: str = './results',
    verbose: bool = True
):
    """
    Run the complete experiment comparing optimizers and feature extractors.
    
    Parameters
    ----------
    dataset : str
        Dataset to use ('cifar10' or 'mnist')
    subset_size : int
        Number of training samples to use (for speed)
    n_iterations : int
        Number of iterations for each optimizer
    output_dir : str
        Directory to save results
    verbose : bool
        Print progress
    """
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"Self-Organizing Systems: SVM Hyperparameter Optimization")
    print(f"{'='*70}")
    print(f"Dataset: {dataset}")
    print(f"Subset size: {subset_size}")
    print(f"Iterations per optimizer: {n_iterations}")
    print(f"Results directory: {run_dir}")
    print(f"{'='*70}\n")
    
    # Load data
    print("Loading data...")
    loader = DataLoader(dataset=dataset, subset_size=subset_size)
    X_train, y_train, X_test, y_test = loader.load()
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Image shape: {X_train[0].shape}")
    
    # Feature extraction methods to compare
    feature_methods = ['hog', 'hog_pca', 'cnn']
    
    all_results = {}
    feature_comparison = {}
    
    for method in feature_methods:
        print(f"\n{'#'*70}")
        print(f"Feature Extraction: {method.upper()}")
        print(f"{'#'*70}")
        
        # Extract features
        X_train_feat, X_test_feat, extraction_time = extract_features(
            X_train, X_test, method=method, pca_components=50, verbose=verbose
        )
        
        # Run optimizer comparison
        results = run_optimizer_comparison(
            X_train_feat, y_train, X_test_feat, y_test,
            n_iterations=n_iterations,
            cv_folds=3,
            verbose=verbose
        )
        
        # Store results
        all_results[method] = results
        
        # Store feature comparison data
        best_optimizer = max(results.items(), key=lambda x: x[1]['best_score'])
        feature_comparison[method.upper()] = {
            'best_accuracy': best_optimizer[1]['best_score'],
            'test_accuracy': best_optimizer[1]['test_accuracy'],
            'best_optimizer': best_optimizer[0],
            'extraction_time': extraction_time
        }
        
        # Print results table
        print(create_results_table(results, method.upper()))
        
        # Plot convergence for this feature method
        convergence_data = {
            name: data['convergence_history'] 
            for name, data in results.items()
        }
        
        plot_convergence(
            convergence_data,
            title=f"Convergence Comparison ({method.upper()} features)",
            save_path=os.path.join(run_dir, f"convergence_{method}.png")
        )
        
        # Plot optimizer comparison
        plot_comparison(
            results,
            title=f"Optimizer Comparison ({method.upper()} features)",
            save_path=os.path.join(run_dir, f"comparison_{method}.png")
        )
    
    # Plot feature extraction comparison
    plot_feature_comparison(
        feature_comparison,
        title=f"Feature Extraction Comparison ({dataset.upper()})",
        save_path=os.path.join(run_dir, "feature_comparison.png")
    )
    
    # Save all results to JSON
    def convert_numpy(obj):
        """Convert numpy types to Python native types for JSON serialization."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(v) for v in obj]
        return obj
    
    results_json = {
        'config': {
            'dataset': dataset,
            'subset_size': subset_size,
            'n_iterations': n_iterations,
            'timestamp': timestamp
        },
        'feature_comparison': convert_numpy(feature_comparison),
        'detailed_results': convert_numpy(all_results)
    }
    
    with open(os.path.join(run_dir, 'results.json'), 'w') as f:
        json.dump(results_json, f, indent=2)
    
    # Print final summary
    print(f"\n{'='*70}")
    print("FINAL SUMMARY")
    print(f"{'='*70}")
    
    print("\nBest Results by Feature Extraction Method:")
    for method, data in feature_comparison.items():
        print(f"  {method}:")
        print(f"    Best CV Accuracy: {data['best_accuracy']:.4f}")
        print(f"    Test Accuracy: {data['test_accuracy']:.4f}")
        print(f"    Best Optimizer: {data['best_optimizer']}")
        print(f"    Extraction Time: {data['extraction_time']:.2f}s")
    
    print(f"\nResults saved to: {run_dir}")
    print(f"{'='*70}")
    
    return all_results, feature_comparison


def main():
    parser = argparse.ArgumentParser(
        description='Self-Organizing Systems: SVM Hyperparameter Optimization with CSO'
    )
    
    parser.add_argument(
        '--dataset', 
        type=str, 
        default='fer2013',
        choices=['cifar10', 'mnist', 'fer2013'],
        help='Dataset to use (default: fer2013)'
    )
    
    parser.add_argument(
        '--subset-size',
        type=int,
        default=5000,
        help='Number of training samples to use (default: 5000)'
    )
    
    parser.add_argument(
        '--iterations',
        type=int,
        default=50,
        help='Number of iterations for each optimizer (default: 50)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./results',
        help='Directory to save results (default: ./results)'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Reduce output verbosity'
    )
    
    args = parser.parse_args()
    
    run_full_experiment(
        dataset=args.dataset,
        subset_size=args.subset_size,
        n_iterations=args.iterations,
        output_dir=args.output_dir,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()
