"""
Bayesian Optimization for Hyperparameters.

Uses Gaussian Process-based Bayesian Optimization via scikit-optimize.
"""

import numpy as np
from typing import Dict, Tuple, Callable, List
import time
from skopt import gp_minimize
from skopt.space import Real, Integer
from .base import BaseOptimizer


class BayesianOptimizer(BaseOptimizer):
    """
    Bayesian optimization using Gaussian Processes.
    
    Parameters
    ----------
    param_space : Dict
        Dictionary defining the parameter search space
    n_initial_points : int
        Number of random points before Bayesian optimization starts
    acq_func : str
        Acquisition function ('EI', 'PI', 'LCB', 'gp_hedge')
    random_state : int
        Random seed for reproducibility
    """
    
    def __init__(
        self, 
        param_space: Dict, 
        n_initial_points: int = 10,
        acq_func: str = 'EI',
        random_state: int = 42
    ):
        super().__init__(param_space, random_state)
        self.n_initial_points = n_initial_points
        self.acq_func = acq_func
        
    def _build_skopt_space(self) -> Tuple[List, List[str]]:
        """Convert param_space to skopt format."""
        dimensions = []
        names = []
        
        for name, (low, high, ptype) in self.param_space.items():
            names.append(name)
            
            if ptype == 'log':
                dimensions.append(Real(low, high, prior='log-uniform', name=name))
            elif ptype == 'int':
                dimensions.append(Integer(low, high, name=name))
            else:
                dimensions.append(Real(low, high, name=name))
        
        return dimensions, names
    
    def optimize(
        self,
        objective_func: Callable[[Dict], float],
        n_iterations: int = 50,
        maximize: bool = True,
        verbose: bool = True
    ) -> Tuple[Dict, float]:
        """Run Bayesian optimization."""
        start_time = time.time()
        
        if verbose:
            print(f"Bayesian Optimization: {n_iterations} iterations")
        
        dimensions, names = self._build_skopt_space()
        
        self.convergence_history = []
        self.all_results = []
        best_so_far = float('-inf') if maximize else float('inf')
        
        # Wrapper function for skopt (it minimizes)
        def objective(values):
            nonlocal best_so_far
            
            params = dict(zip(names, values))
            score = objective_func(params)
            
            self.all_results.append({
                'params': params.copy(),
                'score': score,
                'iteration': len(self.all_results)
            })
            
            # Track best
            is_better = (score > best_so_far) if maximize else (score < best_so_far)
            if is_better:
                best_so_far = score
            
            self.convergence_history.append(best_so_far)
            
            # Return negative for maximization (skopt minimizes)
            return -score if maximize else score
        
        # Run optimization
        result = gp_minimize(
            objective,
            dimensions,
            n_calls=n_iterations,
            n_initial_points=self.n_initial_points,
            acq_func=self.acq_func,
            random_state=self.random_state,
            verbose=verbose
        )
        
        # Extract best params
        self.best_params = dict(zip(names, result.x))
        self.best_score = -result.fun if maximize else result.fun
        self.n_evaluations = n_iterations
        self.optimization_time = time.time() - start_time
        
        if verbose:
            print(f"Bayesian Optimization completed in {self.optimization_time:.2f}s")
            print(f"Best score: {self.best_score:.4f}")
        
        return self.best_params, self.best_score
