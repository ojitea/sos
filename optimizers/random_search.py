"""
Random Search Hyperparameter Optimizer.
"""

import numpy as np
from typing import Dict, Tuple, Callable
import time
from .base import BaseOptimizer


class RandomSearchOptimizer(BaseOptimizer):
    """
    Random search over hyperparameter space.
    
    Parameters
    ----------
    param_space : Dict
        Dictionary defining the parameter search space
    random_state : int
        Random seed for reproducibility
    """
    
    def __init__(self, param_space: Dict, random_state: int = 42):
        super().__init__(param_space, random_state)
    
    def _sample_params(self) -> Dict:
        """Sample random parameters from the search space."""
        params = {}
        
        for name, (low, high, ptype) in self.param_space.items():
            if ptype == 'log':
                # Sample in log space
                log_value = self.rng.uniform(np.log10(low), np.log10(high))
                value = 10 ** log_value
            elif ptype == 'int':
                value = self.rng.randint(low, high + 1)
            else:
                value = self.rng.uniform(low, high)
            
            params[name] = value
        
        return params
    
    def optimize(
        self,
        objective_func: Callable[[Dict], float],
        n_iterations: int = 100,
        maximize: bool = True,
        verbose: bool = True
    ) -> Tuple[Dict, float]:
        """Run random search optimization."""
        start_time = time.time()
        
        if verbose:
            print(f"Random Search: {n_iterations} iterations")
        
        self.best_score = float('-inf') if maximize else float('inf')
        self.best_params = None
        self.convergence_history = []
        self.all_results = []
        
        for i in range(n_iterations):
            params = self._sample_params()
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
            
            if verbose and (i + 1) % 20 == 0:
                print(f"  Iteration {i + 1}/{n_iterations}, Best: {self.best_score:.4f}")
        
        self.n_evaluations = n_iterations
        self.optimization_time = time.time() - start_time
        
        if verbose:
            print(f"Random Search completed in {self.optimization_time:.2f}s")
            print(f"Best score: {self.best_score:.4f}")
        
        return self.best_params, self.best_score
