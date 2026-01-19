"""
Cat Swarm Optimization (CSO) - Implementation from scratch.

CSO is a metaheuristic optimization algorithm inspired by the behavior of cats.
Cats have two modes:
1. Seeking Mode - Cats rest and look around (exploration)
2. Tracing Mode - Cats chase prey (exploitation)

Reference: Chu, S. C., Tsai, P. W., & Pan, J. S. (2006). Cat swarm optimization.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, List, Tuple, Optional, Dict
import copy


@dataclass
class Cat:
    """Represents a single cat in the swarm."""
    position: np.ndarray  # Current position (hyperparameters)
    velocity: np.ndarray  # Current velocity (for tracing mode)
    fitness: float = float('inf')  # Fitness value (lower is better for minimization)
    mode: str = 'seeking'  # 'seeking' or 'tracing'
    
    def __post_init__(self):
        if self.velocity is None:
            self.velocity = np.zeros_like(self.position)


class CatSwarmOptimizer:
    """
    Cat Swarm Optimization algorithm for hyperparameter tuning.
    
    Parameters
    ----------
    n_cats : int
        Number of cats in the swarm
    n_iterations : int
        Maximum number of iterations
    bounds : List[Tuple[float, float]]
        List of (min, max) bounds for each dimension
    mixture_ratio : float
        Ratio of cats in seeking mode (0-1), rest are in tracing mode
    smp : int
        Seeking Memory Pool - number of copies each cat creates in seeking mode
    srd : float
        Seeking Range of Dimension - percentage of dimension range to seek
    cdc : int
        Counts of Dimension to Change - number of dimensions to mutate
    spc : bool
        Self Position Considering - whether cat considers current position
    velocity_ratio : float
        Maximum velocity as ratio of search space range
    c1 : float
        Acceleration coefficient for tracing mode
    w : float
        Inertia weight for velocity update
    seed : int
        Random seed for reproducibility
    """
    
    def __init__(
        self,
        n_cats: int = 30,
        n_iterations: int = 100,
        bounds: List[Tuple[float, float]] = None,
        mixture_ratio: float = 0.8,  # 80% seeking, 20% tracing
        smp: int = 5,  # Seeking Memory Pool
        srd: float = 0.2,  # Seeking Range of Dimension (20%)
        cdc: int = None,  # Counts of Dimension to Change (default: all)
        spc: bool = True,  # Self Position Considering
        velocity_ratio: float = 0.1,
        c1: float = 2.0,
        w: float = 0.7,
        seed: int = 42
    ):
        self.n_cats = n_cats
        self.n_iterations = n_iterations
        self.bounds = bounds
        self.mixture_ratio = mixture_ratio
        self.smp = smp
        self.srd = srd
        self.cdc = cdc
        self.spc = spc
        self.velocity_ratio = velocity_ratio
        self.c1 = c1
        self.w = w
        self.seed = seed
        
        self.rng = np.random.RandomState(seed)
        self.cats: List[Cat] = []
        self.global_best_position: np.ndarray = None
        self.global_best_fitness: float = float('inf')
        self.convergence_history: List[float] = []
        self.evaluation_history: List[Dict] = []
        
    def _initialize_cats(self) -> None:
        """Initialize the cat swarm with random positions."""
        self.cats = []
        n_dims = len(self.bounds)
        
        if self.cdc is None:
            self.cdc = n_dims  # Change all dimensions by default
            
        for _ in range(self.n_cats):
            # Random position within bounds
            position = np.array([
                self.rng.uniform(low, high) 
                for low, high in self.bounds
            ])
            
            # Random initial velocity
            velocity = np.array([
                self.rng.uniform(-1, 1) * self.velocity_ratio * (high - low)
                for low, high in self.bounds
            ])
            
            # Randomly assign mode based on mixture ratio
            mode = 'seeking' if self.rng.random() < self.mixture_ratio else 'tracing'
            
            cat = Cat(position=position, velocity=velocity, mode=mode)
            self.cats.append(cat)
    
    def _clip_position(self, position: np.ndarray) -> np.ndarray:
        """Clip position to be within bounds."""
        clipped = np.array([
            np.clip(position[i], self.bounds[i][0], self.bounds[i][1])
            for i in range(len(self.bounds))
        ])
        return clipped
    
    def _seeking_mode(self, cat: Cat, fitness_func: Callable) -> None:
        """
        Execute seeking mode for a cat.
        Cat creates copies of itself, mutates them, and moves to best position.
        """
        n_dims = len(self.bounds)
        candidates = []
        
        # Number of copies (include self if SPC is True)
        n_copies = self.smp if not self.spc else self.smp - 1
        
        # Create mutated copies
        for _ in range(n_copies):
            new_position = cat.position.copy()
            
            # Select dimensions to change
            dims_to_change = self.rng.choice(
                n_dims, 
                size=min(self.cdc, n_dims), 
                replace=False
            )
            
            for dim in dims_to_change:
                range_size = self.bounds[dim][1] - self.bounds[dim][0]
                mutation = self.rng.uniform(-1, 1) * self.srd * range_size
                new_position[dim] += mutation
            
            new_position = self._clip_position(new_position)
            fitness = fitness_func(new_position)
            candidates.append((new_position, fitness))
            
            # Track evaluation
            self.evaluation_history.append({
                'position': new_position.copy(),
                'fitness': fitness,
                'mode': 'seeking'
            })
        
        # Add self position if SPC is True
        if self.spc:
            candidates.append((cat.position.copy(), cat.fitness))
        
        # Select best candidate using roulette wheel based on fitness
        fitnesses = np.array([c[1] for c in candidates])
        
        # Handle the case where all fitnesses are the same
        if np.max(fitnesses) == np.min(fitnesses):
            probabilities = np.ones(len(candidates)) / len(candidates)
        else:
            # Convert to selection probability (lower fitness = higher probability)
            # Normalize fitnesses to avoid numerical issues
            normalized = (fitnesses - np.min(fitnesses)) / (np.max(fitnesses) - np.min(fitnesses) + 1e-10)
            probabilities = 1 - normalized
            probabilities = probabilities / (probabilities.sum() + 1e-10)
        
        # Select based on probability (favoring better fitness)
        selected_idx = self.rng.choice(len(candidates), p=probabilities)
        cat.position = candidates[selected_idx][0]
        cat.fitness = candidates[selected_idx][1]
    
    def _tracing_mode(self, cat: Cat, fitness_func: Callable) -> None:
        """
        Execute tracing mode for a cat.
        Cat moves toward the global best position.
        """
        r = self.rng.random(len(self.bounds))
        
        # Update velocity
        cat.velocity = (
            self.w * cat.velocity + 
            self.c1 * r * (self.global_best_position - cat.position)
        )
        
        # Clip velocity
        for i in range(len(self.bounds)):
            max_vel = self.velocity_ratio * (self.bounds[i][1] - self.bounds[i][0])
            cat.velocity[i] = np.clip(cat.velocity[i], -max_vel, max_vel)
        
        # Update position
        cat.position = self._clip_position(cat.position + cat.velocity)
        
        # Evaluate new position
        cat.fitness = fitness_func(cat.position)
        
        # Track evaluation
        self.evaluation_history.append({
            'position': cat.position.copy(),
            'fitness': cat.fitness,
            'mode': 'tracing'
        })
    
    def _reassign_modes(self) -> None:
        """Randomly reassign modes to cats based on mixture ratio."""
        for cat in self.cats:
            cat.mode = 'seeking' if self.rng.random() < self.mixture_ratio else 'tracing'
    
    def _update_global_best(self) -> None:
        """Update global best position if a better one is found."""
        for cat in self.cats:
            if cat.fitness < self.global_best_fitness:
                self.global_best_fitness = cat.fitness
                self.global_best_position = cat.position.copy()
    
    def optimize(
        self, 
        fitness_func: Callable[[np.ndarray], float],
        minimize: bool = True,
        verbose: bool = True
    ) -> Tuple[np.ndarray, float, List[float]]:
        """
        Run the CSO optimization.
        
        Parameters
        ----------
        fitness_func : Callable
            Function to optimize. Takes position array, returns fitness value.
        minimize : bool
            If True, minimize the fitness function. If False, maximize.
        verbose : bool
            Print progress information.
            
        Returns
        -------
        best_position : np.ndarray
            Best position found
        best_fitness : float
            Best fitness value
        convergence_history : List[float]
            History of best fitness at each iteration
        """
        # Wrap fitness function for maximization if needed
        if not minimize:
            original_func = fitness_func
            fitness_func = lambda x: -original_func(x)
        
        # Initialize
        self._initialize_cats()
        self.convergence_history = []
        self.evaluation_history = []
        
        # Evaluate initial positions
        for cat in self.cats:
            cat.fitness = fitness_func(cat.position)
            self.evaluation_history.append({
                'position': cat.position.copy(),
                'fitness': cat.fitness,
                'mode': 'init'
            })
        
        # Initialize global best
        self._update_global_best()
        
        # Main optimization loop
        for iteration in range(self.n_iterations):
            # Process each cat based on its mode
            for cat in self.cats:
                if cat.mode == 'seeking':
                    self._seeking_mode(cat, fitness_func)
                else:
                    self._tracing_mode(cat, fitness_func)
            
            # Update global best
            self._update_global_best()
            
            # Record convergence
            self.convergence_history.append(self.global_best_fitness)
            
            # Reassign modes for next iteration
            self._reassign_modes()
            
            if verbose and (iteration + 1) % 5 == 0:  # More frequent updates
                n_evals = len(self.evaluation_history)
                print(f"Iteration {iteration + 1}/{self.n_iterations}, "
                      f"Best Fitness: {self.global_best_fitness:.6f}, "
                      f"Evaluations: {n_evals}")
        
        # Convert back if maximizing
        best_fitness = -self.global_best_fitness if not minimize else self.global_best_fitness
        
        return self.global_best_position, best_fitness, self.convergence_history
    
    def get_n_evaluations(self) -> int:
        """Return total number of fitness evaluations."""
        return len(self.evaluation_history)
