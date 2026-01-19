"""
Base optimizer class for hyperparameter search.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Callable, Any
import numpy as np
import time


class BaseOptimizer(ABC):
    """
    Abstract base class for hyperparameter optimizers.
    
    Parameters
    ----------
    param_space : Dict
        Dictionary defining the parameter search space
        Format: {'param_name': (min, max, 'type')} where type is 'float', 'int', or 'log'
    random_state : int
        Random seed for reproducibility
    """
    
    def __init__(self, param_space: Dict, random_state: int = 42):
        self.param_space = param_space
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
        
        # Results tracking
        self.best_params: Dict = None
        self.best_score: float = None
        self.convergence_history: List[float] = []
        self.all_results: List[Dict] = []
        self.optimization_time: float = 0
        self.n_evaluations: int = 0
        
    @abstractmethod
    def optimize(
        self, 
        objective_func: Callable[[Dict], float],
        n_iterations: int,
        maximize: bool = True,
        verbose: bool = True
    ) -> Tuple[Dict, float]:
        """
        Run the optimization.
        
        Parameters
        ----------
        objective_func : Callable
            Function that takes parameters dict and returns score
        n_iterations : int
            Number of iterations/evaluations
        maximize : bool
            If True, maximize objective. If False, minimize.
        verbose : bool
            Print progress
            
        Returns
        -------
        best_params : Dict
            Best parameters found
        best_score : float
            Best score achieved
        """
        pass
    
    def _decode_params(self, values: np.ndarray) -> Dict:
        """Convert array of values to parameter dictionary."""
        params = {}
        for i, (name, (low, high, ptype)) in enumerate(self.param_space.items()):
            value = values[i]
            
            if ptype == 'log':
                # Value is in log space, convert back
                value = 10 ** value
            
            if ptype == 'int':
                value = int(round(value))
            
            params[name] = value
        
        return params
    
    def _encode_params(self, params: Dict) -> np.ndarray:
        """Convert parameter dictionary to array of values."""
        values = []
        for name, (low, high, ptype) in self.param_space.items():
            value = params[name]
            
            if ptype == 'log':
                value = np.log10(value)
            
            values.append(value)
        
        return np.array(values)
    
    def _get_bounds(self) -> List[Tuple[float, float]]:
        """Get bounds for each parameter."""
        bounds = []
        for name, (low, high, ptype) in self.param_space.items():
            if ptype == 'log':
                bounds.append((np.log10(low), np.log10(high)))
            else:
                bounds.append((low, high))
        return bounds
    
    def get_results_summary(self) -> Dict:
        """Get summary of optimization results."""
        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'n_evaluations': self.n_evaluations,
            'optimization_time': self.optimization_time,
            'convergence_history': self.convergence_history
        }
