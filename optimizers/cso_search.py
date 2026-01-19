"""
CSO (Cat Swarm Optimization) wrapper for hyperparameter optimization.
"""

import numpy as np
from typing import Dict, Tuple, Callable
import time
from .base import BaseOptimizer

try:
    from cso import CatSwarmOptimizer
except ImportError:
    from ..cso import CatSwarmOptimizer


class CSOOptimizer(BaseOptimizer):
    """
    Cat Swarm Optimization for hyperparameter tuning.
    
    Parameters
    ----------
    param_space : Dict
        Dictionary defining the parameter search space
    n_cats : int
        Number of cats in the swarm
    mixture_ratio : float
        Ratio of cats in seeking mode (0-1)
    smp : int
        Seeking Memory Pool size
    srd : float
        Seeking Range of Dimension
    random_state : int
        Random seed for reproducibility
    """
    
    def __init__(
        self, 
        param_space: Dict,
        n_cats: int = 10,  # Reduced from 20 for faster runs
        mixture_ratio: float = 0.7,  # Reduced from 0.8 (less seeking = fewer evals)
        smp: int = 3,  # Reduced from 5 (fewer copies per cat)
        srd: float = 0.2,
        random_state: int = 42
    ):
        super().__init__(param_space, random_state)
        self.n_cats = n_cats
        self.mixture_ratio = mixture_ratio
        self.smp = smp
        self.srd = srd
    
    def optimize(
        self,
        objective_func: Callable[[Dict], float],
        n_iterations: int = 50,
        maximize: bool = True,
        verbose: bool = True
    ) -> Tuple[Dict, float]:
        """Run CSO optimization."""
        start_time = time.time()
        
        if verbose:
            print(f"CSO Optimization: {n_iterations} iterations, {self.n_cats} cats")
        
        bounds = self._get_bounds()
        
        self.all_results = []
        
        # Wrapper function that converts array to params
        def fitness_func(position: np.ndarray) -> float:
            params = self._decode_params(position)
            score = objective_func(params)
            
            self.all_results.append({
                'params': params.copy(),
                'score': score,
                'iteration': len(self.all_results)
            })
            
            return score
        
        # Create and run CSO
        cso = CatSwarmOptimizer(
            n_cats=self.n_cats,
            n_iterations=n_iterations,
            bounds=bounds,
            mixture_ratio=self.mixture_ratio,
            smp=self.smp,
            srd=self.srd,
            seed=self.random_state
        )
        
        # CSO minimizes by default, so we negate for maximization
        best_position, best_score, convergence = cso.optimize(
            fitness_func=fitness_func,
            minimize=not maximize,
            verbose=verbose
        )
        
        # Decode best parameters
        self.best_params = self._decode_params(best_position)
        self.best_score = best_score
        
        # Convert convergence history (negate back if we were maximizing)
        if maximize:
            self.convergence_history = [-c for c in convergence]
        else:
            self.convergence_history = convergence
        
        self.n_evaluations = cso.get_n_evaluations()
        self.optimization_time = time.time() - start_time
        
        if verbose:
            print(f"CSO completed in {self.optimization_time:.2f}s")
            print(f"Best score: {self.best_score:.4f}")
            print(f"Total evaluations: {self.n_evaluations}")
        
        return self.best_params, self.best_score
