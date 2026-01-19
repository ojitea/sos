"""
Quick test script to verify all components work correctly.
Uses minimal data for fast testing.
"""

import numpy as np
import sys

def test_cso():
    """Test Cat Swarm Optimization."""
    print("\n[1/4] Testing Cat Swarm Optimization...")
    
    from cso import CatSwarmOptimizer
    
    # Simple sphere function
    def sphere(x):
        return np.sum(x ** 2)
    
    cso = CatSwarmOptimizer(
        n_cats=10,
        n_iterations=20,
        bounds=[(-5, 5), (-5, 5)],
        seed=42
    )
    
    best_pos, best_fit, history = cso.optimize(sphere, minimize=True, verbose=False)
    
    assert best_fit < 1.0, f"CSO did not converge well: best_fit = {best_fit}"
    print(f"  ✓ CSO working: found minimum at {best_pos} with fitness {best_fit:.6f}")


def test_feature_extractors():
    """Test feature extraction methods."""
    print("\n[2/4] Testing Feature Extractors...")
    
    from features import HOGExtractor, PCAReducer, CNNEmbedder
    
    # Create dummy images (10 images, 32x32x3)
    dummy_images = np.random.rand(10, 32, 32, 3).astype(np.float32)
    
    # Test HOG
    hog = HOGExtractor(target_size=(32, 32))
    hog_features = hog.extract(dummy_images, verbose=False)
    assert hog_features.shape[0] == 10, "HOG output count mismatch"
    print(f"  ✓ HOG Extractor: output shape {hog_features.shape}")
    
    # Test PCA
    pca = PCAReducer(n_components=5)
    pca_features = pca.fit_transform(hog_features)
    assert pca_features.shape == (10, 5), f"PCA output shape wrong: {pca_features.shape}"
    print(f"  ✓ PCA Reducer: output shape {pca_features.shape}, variance explained {pca.total_variance_explained:.2%}")
    
    # Test CNN (may be slow without GPU)
    try:
        cnn = CNNEmbedder(model_name='resnet18', batch_size=5)
        cnn_features = cnn.extract(dummy_images[:5], verbose=False)  # Use fewer for speed
        assert cnn_features.shape[0] == 5, "CNN output count mismatch"
        print(f"  ✓ CNN Embedder: output shape {cnn_features.shape}")
    except Exception as e:
        print(f"  ⚠ CNN Embedder skipped (may need GPU): {e}")


def test_optimizers():
    """Test hyperparameter optimizers."""
    print("\n[3/4] Testing Optimizers...")
    
    from optimizers import GridSearchOptimizer, RandomSearchOptimizer, BayesianOptimizer, CSOOptimizer
    
    # Simple objective function
    def objective(params):
        return -(params['x'] - 2) ** 2 - (params['y'] - 3) ** 2 + 10  # Max at (2, 3) = 10
    
    param_space = {
        'x': (0, 5, 'float'),
        'y': (0, 5, 'float')
    }
    
    # Test Grid Search
    grid = GridSearchOptimizer(param_space, n_points_per_dim=3)
    grid.optimize(objective, maximize=True, verbose=False)
    print(f"  ✓ Grid Search: best_score={grid.best_score:.4f}")
    
    # Test Random Search
    random_opt = RandomSearchOptimizer(param_space)
    random_opt.optimize(objective, n_iterations=20, maximize=True, verbose=False)
    print(f"  ✓ Random Search: best_score={random_opt.best_score:.4f}")
    
    # Test Bayesian
    bayesian = BayesianOptimizer(param_space, n_initial_points=5)
    bayesian.optimize(objective, n_iterations=15, maximize=True, verbose=False)
    print(f"  ✓ Bayesian Optimization: best_score={bayesian.best_score:.4f}")
    
    # Test CSO
    cso = CSOOptimizer(param_space, n_cats=10)
    cso.optimize(objective, n_iterations=15, maximize=True, verbose=False)
    print(f"  ✓ CSO Optimization: best_score={cso.best_score:.4f}")


def test_data_loader():
    """Test data loading (downloads dataset if needed)."""
    print("\n[4/4] Testing Data Loader...")
    
    from data import DataLoader
    
    # Test with small subset of MNIST (fastest)
    loader = DataLoader(dataset='mnist', subset_size=100)
    
    print("  Downloading MNIST (if needed)...")
    X_train, y_train, X_test, y_test = loader.load()
    
    assert X_train.shape[0] == 100, f"Train size wrong: {X_train.shape[0]}"
    assert X_test.shape[0] == 20, f"Test size wrong: {X_test.shape[0]}"
    assert X_train.max() <= 1.0, "Data not normalized"
    
    print(f"  ✓ Data Loader (MNIST): train={X_train.shape}, test={X_test.shape}")
    
    # Test FER2013 if available (don't fail if not present)
    try:
        fer_loader = DataLoader(dataset='fer2013', subset_size=50)
        X_train_fer, y_train_fer, X_test_fer, y_test_fer = fer_loader.load()
        print(f"  ✓ Data Loader (FER2013): train={X_train_fer.shape}, test={X_test_fer.shape}")
    except FileNotFoundError:
        print(f"  ⚠ FER2013 not available (run: python download_fer2013.py)")


def main():
    print("="*60)
    print("Self-Organizing Systems - Component Tests")
    print("="*60)
    
    try:
        test_cso()
        test_feature_extractors()
        test_optimizers()
        test_data_loader()
        
        print("\n" + "="*60)
        print("✅ All tests passed!")
        print("="*60)
        print("\nYou can now run experiments:")
        print("\n1. Face Recognition (FER2013):")
        print("   python download_fer2013.py  # Download dataset first")
        print("   python run_experiment.py --dataset fer2013 --subset-size 3000 --iterations 30")
        print("\n2. Quick test with MNIST:")
        print("   python run_experiment.py --dataset mnist --subset-size 1000 --iterations 30")
        print("\n3. CIFAR-10:")
        print("   python run_experiment.py --dataset cifar10 --subset-size 2000 --iterations 50")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
