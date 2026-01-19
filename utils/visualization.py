"""
Visualization utilities for experiment results.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional
import os


def setup_style():
    """Set up consistent plotting style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12


def plot_convergence(
    convergence_data: Dict[str, List[float]],
    title: str = "Convergence Comparison",
    xlabel: str = "Iteration",
    ylabel: str = "Best Validation Accuracy",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot convergence curves for multiple optimizers.
    
    Parameters
    ----------
    convergence_data : Dict[str, List[float]]
        Dictionary mapping optimizer name to convergence history
    title : str
        Plot title
    xlabel : str
        X-axis label
    ylabel : str
        Y-axis label
    save_path : str, optional
        Path to save the figure
        
    Returns
    -------
    fig : plt.Figure
        Matplotlib figure object
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = sns.color_palette("husl", len(convergence_data))
    
    for i, (name, history) in enumerate(convergence_data.items()):
        iterations = np.arange(1, len(history) + 1)
        ax.plot(iterations, history, label=name, linewidth=2, color=colors[i])
        
        # Mark best point
        best_idx = np.argmax(history)
        ax.scatter(best_idx + 1, history[best_idx], color=colors[i], s=100, 
                   zorder=5, edgecolor='white', linewidth=2)
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc='lower right', frameon=True, fancybox=True, shadow=True)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved convergence plot to {save_path}")
    
    return fig


def plot_comparison(
    results: Dict[str, Dict],
    metrics: List[str] = ['best_score', 'optimization_time', 'n_evaluations'],
    title: str = "Optimizer Comparison",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create bar plot comparing optimizer performance metrics.
    
    Parameters
    ----------
    results : Dict[str, Dict]
        Dictionary mapping optimizer name to results dict
    metrics : List[str]
        Metrics to compare
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
        
    Returns
    -------
    fig : plt.Figure
        Matplotlib figure object
    """
    setup_style()
    
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
    
    if n_metrics == 1:
        axes = [axes]
    
    colors = sns.color_palette("husl", len(results))
    optimizer_names = list(results.keys())
    
    metric_labels = {
        'best_score': 'Best Validation Accuracy',
        'optimization_time': 'Optimization Time (s)',
        'n_evaluations': 'Number of Evaluations'
    }
    
    for ax, metric in zip(axes, metrics):
        values = [results[name].get(metric, 0) for name in optimizer_names]
        
        bars = ax.bar(optimizer_names, values, color=colors, edgecolor='white', linewidth=2)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.4f}' if isinstance(value, float) else str(value),
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=10)
        
        ax.set_ylabel(metric_labels.get(metric, metric))
        ax.set_title(metric_labels.get(metric, metric))
        ax.tick_params(axis='x', rotation=45)
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison plot to {save_path}")
    
    return fig


def plot_feature_comparison(
    feature_results: Dict[str, Dict[str, float]],
    title: str = "Feature Extraction Comparison",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot comparison of different feature extraction methods.
    
    Parameters
    ----------
    feature_results : Dict[str, Dict[str, float]]
        Dictionary mapping feature method to metrics dict
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
        
    Returns
    -------
    fig : plt.Figure
        Matplotlib figure object
    """
    setup_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    feature_names = list(feature_results.keys())
    colors = sns.color_palette("Set2", len(feature_names))
    
    # Plot 1: Accuracy comparison
    accuracies = [feature_results[name].get('best_accuracy', 0) for name in feature_names]
    bars1 = axes[0].bar(feature_names, accuracies, color=colors, edgecolor='white', linewidth=2)
    
    for bar, value in zip(bars1, accuracies):
        height = bar.get_height()
        axes[0].annotate(f'{value:.2%}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    axes[0].set_ylabel('Validation Accuracy')
    axes[0].set_title('Best Accuracy by Feature Extraction Method')
    axes[0].set_ylim(0, 1.1)
    
    # Plot 2: Feature extraction time
    times = [feature_results[name].get('extraction_time', 0) for name in feature_names]
    bars2 = axes[1].bar(feature_names, times, color=colors, edgecolor='white', linewidth=2)
    
    for bar, value in zip(bars2, times):
        height = bar.get_height()
        axes[1].annotate(f'{value:.1f}s',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=11)
    
    axes[1].set_ylabel('Extraction Time (seconds)')
    axes[1].set_title('Feature Extraction Time')
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved feature comparison plot to {save_path}")
    
    return fig


def plot_time_to_best(
    results: Dict[str, Dict],
    target_score: float = 0.9,
    title: str = "Time to Reach Target Accuracy",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot time taken by each optimizer to reach a target accuracy.
    
    Parameters
    ----------
    results : Dict[str, Dict]
        Dictionary mapping optimizer name to results dict with convergence_history
    target_score : float
        Target accuracy to reach
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
        
    Returns
    -------
    fig : plt.Figure
        Matplotlib figure object
    """
    setup_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    optimizer_names = []
    iterations_to_target = []
    colors_used = []
    
    colors = sns.color_palette("husl", len(results))
    
    for i, (name, data) in enumerate(results.items()):
        history = data.get('convergence_history', [])
        
        # Find first iteration where target is reached
        reached = False
        for j, score in enumerate(history):
            if score >= target_score:
                optimizer_names.append(name)
                iterations_to_target.append(j + 1)
                colors_used.append(colors[i])
                reached = True
                break
        
        if not reached:
            optimizer_names.append(name)
            iterations_to_target.append(len(history))  # Never reached
            colors_used.append('gray')
    
    bars = ax.barh(optimizer_names, iterations_to_target, color=colors_used, 
                   edgecolor='white', linewidth=2)
    
    # Add value labels
    for bar, value, color in zip(bars, iterations_to_target, colors_used):
        width = bar.get_width()
        label = f'{value} iter' if color != 'gray' else 'Not reached'
        ax.annotate(label,
                   xy=(width, bar.get_y() + bar.get_height() / 2),
                   xytext=(3, 0),
                   textcoords="offset points",
                   ha='left', va='center', fontsize=10)
    
    ax.set_xlabel('Iterations to Reach Target')
    ax.set_title(f'{title}\n(Target: {target_score:.1%} accuracy)')
    ax.axvline(x=np.mean(iterations_to_target), color='red', linestyle='--', 
               label=f'Mean: {np.mean(iterations_to_target):.1f}', alpha=0.7)
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved time-to-best plot to {save_path}")
    
    return fig


def create_results_table(
    results: Dict[str, Dict],
    feature_name: str = ""
) -> str:
    """
    Create a formatted results table as string.
    
    Parameters
    ----------
    results : Dict[str, Dict]
        Dictionary mapping optimizer name to results dict
    feature_name : str
        Name of feature extraction method
        
    Returns
    -------
    table : str
        Formatted table string
    """
    header = f"\n{'='*70}\n"
    header += f"Results for {feature_name}\n" if feature_name else ""
    header += f"{'='*70}\n"
    
    table = header
    table += f"{'Optimizer':<20} {'Best Score':<15} {'Time (s)':<12} {'Evaluations':<12}\n"
    table += f"{'-'*70}\n"
    
    for name, data in results.items():
        score = data.get('best_score', 0)
        time_taken = data.get('optimization_time', 0)
        n_evals = data.get('n_evaluations', 0)
        
        table += f"{name:<20} {score:<15.4f} {time_taken:<12.2f} {n_evals:<12}\n"
    
    table += f"{'='*70}\n"
    
    return table
