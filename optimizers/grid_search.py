"""
Grid Search Hyperparameter Optimizer.
"""

import numpy as np
from typing import Dict, Tuple, Callable, List
import time
from itertools import product
from .base import BaseOptimizer


class GridSearchOptimizer(BaseOptimizer):
    """
    Grid search over hyperparameter space.
    
    Parameters
    ----------
    param_space : Dict
        Dictionary defining the parameter search space
    n_points_per_dim : int
        Number of grid points per dimension
    random_state : int
        Random seed for reproducibility
    """
    
    def __init__(
        self, 
        param_space: Dict, 
        n_points_per_dim: int = 5,
        random_state: int = 42
    ):
        super().__init__(param_space, random_state)
        self.n_points_per_dim = n_points_per_dim
        
    def _create_grid(self) -> List[Dict]:
        """Create grid of parameter combinations."""
        param_grids = {}
        
        for name, (low, high, ptype) in self.param_space.items():
            if ptype == 'log':
                values = np.logspace(np.log10(low), np.log10(high), self.n_points_per_dim)
            elif ptype == 'int':
                values = np.linspace(low, high, self.n_points_per_dim)
                values = np.unique(np.round(values).astype(int))
            else:
                values = np.linspace(low, high, self.n_points_per_dim)
            
            param_grids[name] = values
        
        # Create all combinations
        keys = list(param_grids.keys())
        combinations = list(product(*[param_grids[k] for k in keys]))
        
        grid = [dict(zip(keys, combo)) for combo in combinations]
        return grid
    
    def optimize(
        self,
        objective_func: Callable[[Dict], float],
        n_iterations: int = None,  # Ignored for grid search
        maximize: bool = True,
        verbose: bool = True
    ) -> Tuple[Dict, float]:
        """Run grid search optimization."""
        start_time = time.time()
        
        grid = self._create_grid()
        
        if verbose:
            print(f"Grid Search: {len(grid)} combinations to evaluate")
        
        self.best_score = float('-inf') if maximize else float('inf')
        self.best_params = None
        self.convergence_history = []
        self.all_results = []
        
        for i, params in enumerate(grid):
            score = objective_func(params)
            
            self.all_results.append({
                'params': params.copy(),
                'score': score,
                'iteration': i
            })
            
            # Update best
            is_better = (score > self.best_score) if maximize else (score < self.best_score)
            if is_better:
                self.best_score = score
                self.best_params = params.copy()
            
            self.convergence_history.append(self.best_score)
            
            if verbose and (i + 1) % 10 == 0:
                print(f"  Evaluated {i + 1}/{len(grid)}, Best: {self.best_score:.4f}")
        
        self.n_evaluations = len(grid)
        self.optimization_time = time.time() - start_time
        
        if verbose:
            print(f"Grid Search completed in {self.optimization_time:.2f}s")
            print(f"Best score: {self.best_score:.4f}")
        
        return self.best_params, self.best_score
