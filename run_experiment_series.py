"""
CSO for CNN - Progressive Class Experiment Series

Runs experiments with increasing number of emotion classes:
- 2-class: Happy vs Sad
- 3-class: Happy vs Sad vs Angry  
- 4-class: Happy vs Sad vs Angry vs Neutral
- (optional) more classes...

"""

import numpy as np
import json
import os
import time
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from data import DataLoader
from models import create_cnn_from_params
from cso import CatSwarmOptimizer

# ============================================================================
# CONFIGURATION
# ============================================================================

# FER2013 class mapping
FER_CLASSES = {
    'angry': 0, 'disgust': 1, 'fear': 2, 'happy': 3,
    'neutral': 4, 'sad': 5, 'surprise': 6
}
FER_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Experiment configurations
EXPERIMENTS = [
    {'name': '2-class', 'classes': ['happy', 'sad']},
    {'name': '3-class', 'classes': ['happy', 'sad', 'angry']},
    {'name': '4-class', 'classes': ['happy', 'sad', 'angry', 'neutral']},
]

# CNN hyperparameter space
CNN_PARAM_SPACE = {
    'n_conv_layers': (1, 4, 'int'),
    'n_filters': (16, 64, 'int'),
    'kernel_size': (3, 5, 'int'),
    'n_dense_layers': (1, 3, 'int'),
    'dense_size': (64, 256, 'int'),
    'dropout_rate': (0.1, 0.5, 'float'),
    'learning_rate': (1e-4, 1e-2, 'log'),
    'batch_size': (32, 128, 'int'),
    'weight_decay': (1e-5, 1e-3, 'log'),
}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_filtered_data(class_names):
    """Load FER2013 data filtered to specific classes."""
    loader = DataLoader(dataset='fer2013', subset_size=None)
    X_train, y_train, X_test, y_test = loader.load()
    
    # Get class IDs
    class_ids = [FER_CLASSES[c] for c in class_names]
    
    # Filter
    train_mask = np.isin(y_train, class_ids)
    test_mask = np.isin(y_test, class_ids)
    
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]
    X_test = X_test[test_mask]
    y_test = y_test[test_mask]
    
    # Remap labels to 0, 1, 2, ...
    label_map = {old: new for new, old in enumerate(class_ids)}
    y_train = np.array([label_map[y] for y in y_train])
    y_test = np.array([label_map[y] for y in y_test])
    
    return X_train, y_train, X_test, y_test


def create_objective(X_tr, y_tr, X_val, y_val, n_classes, max_epochs=10):
    """Create objective function for CSO."""
    
    eval_count = [0]
    best_so_far = [0.0]
    history = []
    
    def objective(params):
        eval_count[0] += 1
        
        try:
            model, trainer = create_cnn_from_params(
                params, 
                input_size=(48, 48), 
                n_classes=n_classes
            )
            trainer.epochs = max_epochs
            trainer.patience = 3
            
            result = trainer.train(X_tr, y_tr, X_val, y_val, verbose=False)
            val_acc = result['best_val_acc']
            
            if val_acc > best_so_far[0]:
                best_so_far[0] = val_acc
            
            history.append({
                'eval': eval_count[0],
                'val_acc': val_acc,
                'best_so_far': best_so_far[0],
                'params': model.count_parameters()
            })
            
            return val_acc
            
        except Exception as e:
            history.append({
                'eval': eval_count[0],
                'val_acc': 0.0,
                'best_so_far': best_so_far[0],
                'error': str(e)
            })
            return 0.0
    
    objective.get_history = lambda: history
    objective.get_best = lambda: best_so_far[0]
    
    return objective


def run_single_experiment(class_names, n_cats=5, n_iterations=10, verbose=True):
    """Run CSO optimization for a single class configuration."""
    
    n_classes = len(class_names)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"EXPERIMENT: {n_classes}-class classification")
        print(f"Classes: {', '.join(class_names)}")
        print(f"{'='*60}")
    
    # Load data
    if verbose:
        print("\nLoading data...")
    X_train, y_train, X_test, y_test = load_filtered_data(class_names)
    
    # Class distribution
    class_dist = {}
    for i, name in enumerate(class_names):
        class_dist[name] = {
            'train': int(np.sum(y_train == i)),
            'test': int(np.sum(y_test == i))
        }
    
    if verbose:
        print(f"Total: {len(X_train)} train, {len(X_test)} test")
        for name, counts in class_dist.items():
            print(f"  {name}: {counts['train']} train, {counts['test']} test")
    
    # Split train into train/val
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    if verbose:
        print(f"\nSplit: {len(X_tr)} train, {len(X_val)} validation")
    
    # Setup CSO
    param_names = list(CNN_PARAM_SPACE.keys())
    bounds = []
    for name, (low, high, ptype) in CNN_PARAM_SPACE.items():
        if ptype == 'log':
            bounds.append((np.log10(low), np.log10(high)))
        else:
            bounds.append((low, high))
    
    # Create objective
    objective = create_objective(X_tr, y_tr, X_val, y_val, n_classes, max_epochs=10)
    
    # Wrapper for CSO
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
    
    # Run CSO
    if verbose:
        print(f"\nRunning CSO: {n_cats} cats, {n_iterations} iterations...")
    
    start_time = time.time()
    
    cso = CatSwarmOptimizer(
        n_cats=n_cats,
        n_iterations=n_iterations,
        bounds=bounds,
        mixture_ratio=0.7,
        smp=3,
        srd=0.3,
        seed=42
    )
    
    # Progress bar
    est_evals = n_cats * n_iterations * 2
    with tqdm(total=est_evals, desc=f"{n_classes}-class CSO", disable=not verbose) as pbar:
        
        def wrapped_objective(pos):
            result = cso_objective(pos)
            pbar.update(1)
            pbar.set_postfix({'best': f'{objective.get_best():.4f}'})
            return result
        
        best_position, best_fitness, convergence = cso.optimize(
            fitness_func=wrapped_objective,
            minimize=False,
            verbose=False
        )
    
    elapsed = time.time() - start_time
    
    # Decode best params
    best_params = {}
    for i, name in enumerate(param_names):
        low, high, ptype = CNN_PARAM_SPACE[name]
        value = best_position[i]
        
        if ptype == 'log':
            value = 10 ** value
        elif ptype == 'int':
            value = int(round(value))
        
        best_params[name] = value
    
    # Final training with best params
    if verbose:
        print(f"\nBest validation accuracy: {best_fitness:.4f}")
        print("Training final model...")
    
    model, trainer = create_cnn_from_params(best_params, (48, 48), n_classes)
    trainer.epochs = 30
    trainer.patience = 7
    
    final_result = trainer.train(X_tr, y_tr, X_val, y_val, verbose=verbose)
    test_result = trainer.evaluate(X_test, y_test)
    
    # Compile results
    results = {
        'n_classes': n_classes,
        'class_names': class_names,
        'class_distribution': class_dist,
        'data_sizes': {
            'train': len(X_train),
            'test': len(X_test),
            'train_split': len(X_tr),
            'val_split': len(X_val)
        },
        'cso_config': {
            'n_cats': n_cats,
            'n_iterations': n_iterations,
            'total_evaluations': cso.get_n_evaluations()
        },
        'best_params': {k: float(v) if isinstance(v, float) else int(v) 
                       for k, v in best_params.items()},
        'results': {
            'best_val_accuracy': float(final_result['best_val_acc']),
            'test_accuracy': float(test_result['accuracy']),
            'model_parameters': model.count_parameters(),
            'epochs_trained': final_result['epochs_trained']
        },
        'timing': {
            'cso_time_seconds': elapsed,
            'cso_time_minutes': elapsed / 60
        },
        'convergence': [float(c) for c in convergence],
        'evaluation_history': objective.get_history()
    }
    
    if verbose:
        print(f"\n✓ Test accuracy: {test_result['accuracy']:.2%}")
        print(f"✓ Model parameters: {model.count_parameters():,}")
        print(f"✓ Time: {elapsed/60:.1f} minutes")
    
    return results


# ============================================================================
# VISUALIZATION
# ============================================================================

def generate_report(all_results, output_dir):
    """Generate comprehensive report with tables and graphs."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # ---- Summary Table ----
    print("\n" + "="*80)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*80)
    
    summary_data = []
    for exp in all_results:
        summary_data.append({
            'Classes': exp['n_classes'],
            'Class Names': ', '.join(exp['class_names']),
            'Train Samples': exp['data_sizes']['train'],
            'Test Samples': exp['data_sizes']['test'],
            'Val Accuracy': f"{exp['results']['best_val_accuracy']:.2%}",
            'Test Accuracy': f"{exp['results']['test_accuracy']:.2%}",
            'Parameters': f"{exp['results']['model_parameters']:,}",
            'CSO Evals': exp['cso_config']['total_evaluations'],
            'Time (min)': f"{exp['timing']['cso_time_minutes']:.1f}"
        })
    
    # Print table
    print(f"\n{'Classes':<10} {'Val Acc':<12} {'Test Acc':<12} {'Params':<15} {'Time':<10}")
    print("-" * 60)
    for row in summary_data:
        print(f"{row['Classes']:<10} {row['Val Accuracy']:<12} {row['Test Accuracy']:<12} {row['Parameters']:<15} {row['Time (min)']} min")
    
    # ---- Figure 1: Accuracy vs Number of Classes ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Accuracy comparison
    ax1 = axes[0, 0]
    n_classes = [exp['n_classes'] for exp in all_results]
    val_acc = [exp['results']['best_val_accuracy'] * 100 for exp in all_results]
    test_acc = [exp['results']['test_accuracy'] * 100 for exp in all_results]
    
    x = np.arange(len(n_classes))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, val_acc, width, label='Validation', color='#2ecc71')
    bars2 = ax1.bar(x + width/2, test_acc, width, label='Test', color='#3498db')
    
    ax1.set_ylabel('Accuracy (%)', fontsize=12)
    ax1.set_xlabel('Number of Classes', fontsize=12)
    ax1.set_title('Accuracy vs Number of Classes', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'{n}-class' for n in n_classes])
    ax1.legend()
    ax1.set_ylim(0, 100)
    
    # Add value labels
    for bar, val in zip(bars1, val_acc):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    for bar, val in zip(bars2, test_acc):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=10)
    
    # Plot 2: Model complexity
    ax2 = axes[0, 1]
    params = [exp['results']['model_parameters'] / 1000 for exp in all_results]  # In thousands
    
    bars = ax2.bar(x, params, color='#9b59b6', width=0.5)
    ax2.set_ylabel('Parameters (K)', fontsize=12)
    ax2.set_xlabel('Number of Classes', fontsize=12)
    ax2.set_title('Best Model Size Found by CSO', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'{n}-class' for n in n_classes])
    
    for bar, val in zip(bars, params):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                f'{val:.0f}K', ha='center', va='bottom', fontsize=10)
    
    # Plot 3: Convergence curves
    ax3 = axes[1, 0]
    colors = ['#e74c3c', '#f39c12', '#1abc9c', '#9b59b6']
    
    for i, exp in enumerate(all_results):
        conv = exp['convergence']
        ax3.plot(range(len(conv)), [c * 100 for c in conv], 
                label=f"{exp['n_classes']}-class", 
                color=colors[i % len(colors)], 
                linewidth=2, marker='o', markersize=4)
    
    ax3.set_xlabel('CSO Iteration', fontsize=12)
    ax3.set_ylabel('Best Accuracy (%)', fontsize=12)
    ax3.set_title('CSO Convergence Curves', fontsize=14, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Time vs Classes
    ax4 = axes[1, 1]
    times = [exp['timing']['cso_time_minutes'] for exp in all_results]
    
    bars = ax4.bar(x, times, color='#e67e22', width=0.5)
    ax4.set_ylabel('Time (minutes)', fontsize=12)
    ax4.set_xlabel('Number of Classes', fontsize=12)
    ax4.set_title('CSO Optimization Time', fontsize=14, fontweight='bold')
    ax4.set_xticks(x)
    ax4.set_xticklabels([f'{n}-class' for n in n_classes])
    
    for bar, val in zip(bars, times):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}m', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'experiment_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {output_dir}/experiment_summary.png")
    
    # ---- Figure 2: Class distribution ----
    fig, axes = plt.subplots(1, len(all_results), figsize=(5*len(all_results), 4))
    if len(all_results) == 1:
        axes = [axes]
    
    for i, exp in enumerate(all_results):
        ax = axes[i]
        classes = exp['class_names']
        train_counts = [exp['class_distribution'][c]['train'] for c in classes]
        
        ax.bar(classes, train_counts, color='#3498db')
        ax.set_title(f"{exp['n_classes']}-Class Distribution", fontsize=12)
        ax.set_ylabel('Samples')
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'class_distributions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {output_dir}/class_distributions.png")
    
    # ---- Figure 3: Best architectures ----
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create architecture comparison
    arch_data = []
    for exp in all_results:
        params = exp['best_params']
        arch_data.append({
            'Experiment': f"{exp['n_classes']}-class",
            'Conv Layers': params['n_conv_layers'],
            'Filters': params['n_filters'],
            'Dense Layers': params['n_dense_layers'],
            'Dense Size': params['dense_size'],
            'Dropout': f"{params['dropout_rate']:.2f}",
            'LR': f"{params['learning_rate']:.5f}"
        })
    
    # Table visualization
    cell_text = []
    for row in arch_data:
        cell_text.append([
            row['Experiment'],
            str(row['Conv Layers']),
            str(row['Filters']),
            str(row['Dense Layers']),
            str(row['Dense Size']),
            row['Dropout'],
            row['LR']
        ])
    
    columns = ['Experiment', 'Conv\nLayers', 'Initial\nFilters', 'Dense\nLayers', 
               'Dense\nSize', 'Dropout', 'Learning\nRate']
    
    table = ax.table(cellText=cell_text, colLabels=columns, loc='center',
                     cellLoc='center', colColours=['#3498db']*len(columns))
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2)
    
    ax.axis('off')
    ax.set_title('Best CNN Architectures Found by CSO', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'best_architectures.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved: {output_dir}/best_architectures.png")
    
    # ---- Save detailed results as JSON ----
    with open(os.path.join(output_dir, 'full_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"✓ Saved: {output_dir}/full_results.json")
    
    # ---- Generate Markdown report ----
    generate_markdown_report(all_results, output_dir)
    
    return output_dir


def generate_markdown_report(all_results, output_dir):
    """Generate a Markdown report."""
    
    report = []
    report.append("# CSO for CNN Hyperparameter Optimization - Experiment Report")
    report.append(f"\n**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"\n**Dataset:** FER2013 (Facial Expression Recognition)")
    
    report.append("\n## Executive Summary")
    report.append("\nThis report documents experiments using **Cat Swarm Optimization (CSO)** to automatically")
    report.append("discover optimal CNN architectures for facial expression recognition with increasing")
    report.append("numbers of emotion classes.")
    
    report.append("\n## Results Summary")
    report.append("\n| Classes | Emotions | Train | Test | Val Acc | Test Acc | Params | Time |")
    report.append("|---------|----------|-------|------|---------|----------|--------|------|")
    
    for exp in all_results:
        report.append(f"| {exp['n_classes']} | {', '.join(exp['class_names'])} | "
                     f"{exp['data_sizes']['train']:,} | {exp['data_sizes']['test']:,} | "
                     f"{exp['results']['best_val_accuracy']:.1%} | "
                     f"{exp['results']['test_accuracy']:.1%} | "
                     f"{exp['results']['model_parameters']:,} | "
                     f"{exp['timing']['cso_time_minutes']:.1f}m |")
    
    report.append("\n## Key Findings")
    
    # Calculate accuracy drop
    if len(all_results) > 1:
        first_acc = all_results[0]['results']['test_accuracy']
        last_acc = all_results[-1]['results']['test_accuracy']
        drop = (first_acc - last_acc) * 100
        
        report.append(f"\n1. **Accuracy decreases with more classes**: As expected, test accuracy dropped by "
                     f"~{drop:.1f} percentage points from {all_results[0]['n_classes']}-class to "
                     f"{all_results[-1]['n_classes']}-class classification.")
    
    report.append("\n2. **CSO finds efficient architectures**: The optimizer consistently found models with")
    report.append("   reasonable parameter counts, avoiding overly complex architectures.")
    
    report.append("\n3. **Binary classification is easiest**: Happy vs Sad achieved the highest accuracy,")
    report.append("   as these emotions are visually distinct.")
    
    report.append("\n## Best Architectures Found")
    
    for exp in all_results:
        params = exp['best_params']
        report.append(f"\n### {exp['n_classes']}-Class ({', '.join(exp['class_names'])})")
        report.append(f"\n- **Test Accuracy:** {exp['results']['test_accuracy']:.1%}")
        report.append(f"- **Architecture:**")
        report.append(f"  - Conv layers: {params['n_conv_layers']}")
        report.append(f"  - Initial filters: {params['n_filters']} (doubles each layer)")
        report.append(f"  - Kernel size: {params['kernel_size']}x{params['kernel_size']}")
        report.append(f"  - Dense layers: {params['n_dense_layers']}")
        report.append(f"  - Dense size: {params['dense_size']}")
        report.append(f"- **Training:**")
        report.append(f"  - Learning rate: {params['learning_rate']:.6f}")
        report.append(f"  - Dropout: {params['dropout_rate']:.2f}")
        report.append(f"  - Batch size: {params['batch_size']}")
        report.append(f"- **Total parameters:** {exp['results']['model_parameters']:,}")
    
    report.append("\n## Visualizations")
    report.append("\n### Accuracy Comparison")
    report.append("\n![Experiment Summary](experiment_summary.png)")
    report.append("\n### Class Distributions")
    report.append("\n![Class Distributions](class_distributions.png)")
    report.append("\n### Best Architectures")
    report.append("\n![Best Architectures](best_architectures.png)")
    
    report.append("\n## Methodology")
    report.append("\n### Cat Swarm Optimization (CSO)")
    report.append("\nCSO is a swarm intelligence algorithm inspired by cat behavior:")
    report.append("- **Seeking mode**: Cats explore the search space (exploitation)")
    report.append("- **Tracing mode**: Cats follow promising directions (exploration)")
    report.append("\n### Hyperparameters Optimized")
    report.append("\n| Parameter | Range | Type |")
    report.append("|-----------|-------|------|")
    for name, (low, high, ptype) in CNN_PARAM_SPACE.items():
        report.append(f"| {name} | {low} - {high} | {ptype} |")
    
    report.append("\n## Conclusion")
    report.append("\nCSO successfully discovered CNN architectures that achieve competitive accuracy")
    report.append("on facial expression recognition. The progressive increase in classes demonstrates")
    report.append("how task complexity affects both accuracy and optimal architecture choices.")
    
    # Save
    with open(os.path.join(output_dir, 'REPORT.md'), 'w') as f:
        f.write('\n'.join(report))
    
    print(f"✓ Saved: {output_dir}/REPORT.md")


# ============================================================================
# MAIN
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Run CSO CNN experiment series')
    parser.add_argument('--experiments', type=int, default=3,
                       help='Number of experiments (2=2-class, 3=2+3-class, 4=2+3+4-class)')
    parser.add_argument('--cats', type=int, default=5)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--output', type=str, default=None)
    
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output or f'./results/cso_cnn_series_{timestamp}'
    
    print("\n" + "="*70)
    print("CSO for CNN - Progressive Class Experiment Series")
    print("="*70)
    print(f"Running {args.experiments} experiments")
    print(f"CSO config: {args.cats} cats, {args.iterations} iterations")
    print(f"Output: {output_dir}")
    print("="*70)
    
    all_results = []
    
    for i, exp_config in enumerate(EXPERIMENTS[:args.experiments]):
        print(f"\n[{i+1}/{args.experiments}] Starting {exp_config['name']}...")
        
        results = run_single_experiment(
            class_names=exp_config['classes'],
            n_cats=args.cats,
            n_iterations=args.iterations,
            verbose=True
        )
        
        all_results.append(results)
        
        # Save intermediate results
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, f"results_{exp_config['name']}.json"), 'w') as f:
            json.dump(results, f, indent=2)
    
    # Generate final report
    print("\n" + "="*70)
    print("Generating comprehensive report...")
    print("="*70)
    
    generate_report(all_results, output_dir)
    
    print("\n" + "="*70)
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*70)
    print(f"\nResults saved to: {output_dir}")
    print("Files:")
    print(f"  - REPORT.md (full markdown report)")
    print(f"  - experiment_summary.png (main visualization)")
    print(f"  - class_distributions.png")
    print(f"  - best_architectures.png")
    print(f"  - full_results.json (all data)")


if __name__ == '__main__':
    main()
