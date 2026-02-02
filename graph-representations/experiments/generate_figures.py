#!/usr/bin/env python3
"""
Generate all figures for the README and documentation.

Run this script to create the figures/ directory with all visualizations.
"""

import sys
sys.path.insert(0, '..')

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Import our modules
from data import SimpleGraph, BipartiteGraph, TemporalGraph, Hypergraph
from operators import simple_diffusion, temporal_diffusion, bipartite_diffusion, hypergraph_diffusion
from operators.hypergraph_laplacian import compare_hypergraph_spectra, hypergraph_embedding, clique_embedding

# Create figures directory
FIGURES_DIR = Path(__file__).parent.parent / 'figures'
FIGURES_DIR.mkdir(exist_ok=True)

# Style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


def generate_simple_diffusion_figure():
    """Generate simple graph diffusion figure."""
    print("Generating simple diffusion figure...")

    simple_graph = SimpleGraph.karate_club()
    A = simple_graph.get_adjacency_matrix()

    signal = np.zeros(34)
    signal[0] = 1.0

    trajectory = simple_diffusion(A, signal, n_steps=20, alpha=0.3)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].bar(range(34), trajectory[0], color='steelblue')
    axes[0].set_title('Initial Signal (t=0)')
    axes[0].set_xlabel('Node')
    axes[0].set_ylabel('Signal Value')

    axes[1].bar(range(34), trajectory[5], color='darkorange')
    axes[1].set_title('After 5 Steps')
    axes[1].set_xlabel('Node')

    axes[2].bar(range(34), trajectory[20], color='forestgreen')
    axes[2].set_title('After 20 Steps (Near Equilibrium)')
    axes[2].set_xlabel('Node')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'simple_diffusion.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_temporal_comparison_figure():
    """Generate temporal vs static diffusion comparison."""
    print("Generating temporal diffusion comparison figure...")

    temporal_graph = TemporalGraph.spreading_example()
    tensor = temporal_graph.get_temporal_tensor()

    signal = np.zeros(5)
    signal[0] = 1.0

    temporal_traj, static_traj = temporal_diffusion(tensor, signal, alpha=0.5)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    times = [0, 2, 4]
    labels = ['Time 0 (Start)', 'Time 2', 'Time 4 (End)']

    for i, (t, label) in enumerate(zip(times, labels)):
        idx = min(t, len(temporal_traj)-1)

        axes[0, i].bar(range(5), temporal_traj[idx], color='forestgreen', alpha=0.8)
        axes[0, i].set_title(f'{label}\n(Correct - Temporal)')
        axes[0, i].set_xlabel('Node')
        axes[0, i].set_ylim(0, 1.1)
        if i == 0:
            axes[0, i].set_ylabel('Signal Value')

        axes[1, i].bar(range(5), static_traj[idx], color='crimson', alpha=0.8)
        axes[1, i].set_title(f'{label}\n(Incorrect - Static)')
        axes[1, i].set_xlabel('Node')
        axes[1, i].set_ylim(0, 1.1)
        if i == 0:
            axes[1, i].set_ylabel('Signal Value')

    fig.suptitle('Temporal vs Static Diffusion\n(Static creates spurious spreading)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'temporal_diffusion_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_bipartite_diffusion_figure():
    """Generate bipartite diffusion figure."""
    print("Generating bipartite diffusion figure...")

    bipartite_graph = BipartiteGraph.user_item_example()
    B = bipartite_graph.get_biadjacency_matrix()

    signal_left = np.zeros(5)
    signal_left[0] = 1.0

    left_traj, right_traj = bipartite_diffusion(B, signal_left, n_steps=10, alpha=0.5)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    times = [0, 3, 6, 10]

    for i, t in enumerate(times):
        axes[0, i].bar(range(5), left_traj[t], color='steelblue', alpha=0.8)
        axes[0, i].set_title(f'Step {t}')
        axes[0, i].set_xticks(range(5))
        axes[0, i].set_xticklabels(['Alice', 'Bob', 'Carol', 'David', 'Eve'], rotation=45, ha='right')
        axes[0, i].set_ylim(0, 1.1)
        if i == 0:
            axes[0, i].set_ylabel('Users\n(Left Partition)')

        axes[1, i].bar(range(4), right_traj[t], color='darkorange', alpha=0.8)
        axes[1, i].set_xticks(range(4))
        axes[1, i].set_xticklabels(['Book', 'Movie', 'Game', 'Music'], rotation=45, ha='right')
        axes[1, i].set_ylim(0, 1.1)
        if i == 0:
            axes[1, i].set_ylabel('Items\n(Right Partition)')

    fig.suptitle('Bipartite Diffusion: Signal Alternates Between Partitions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'bipartite_diffusion.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_hypergraph_comparison_figure():
    """Generate hypergraph vs clique diffusion comparison."""
    print("Generating hypergraph diffusion comparison figure...")

    hypergraph = Hypergraph.coauthorship_example()
    H = hypergraph.get_incidence_matrix()

    signal = np.zeros(8)
    signal[0] = 1.0

    hyper_traj, clique_traj = hypergraph_diffusion(H, signal, n_steps=15, alpha=0.4)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    times = [0, 3, 8, 15]

    for i, t in enumerate(times):
        axes[0, i].bar(range(8), hyper_traj[t], color='forestgreen', alpha=0.8)
        axes[0, i].set_title(f'Step {t}')
        axes[0, i].set_xticks(range(8))
        axes[0, i].set_xticklabels([n[:3] for n in hypergraph.node_labels], rotation=45)
        axes[0, i].set_ylim(0, 1.1)
        if i == 0:
            axes[0, i].set_ylabel('Correct\n(Hypergraph)')

        axes[1, i].bar(range(8), clique_traj[t], color='crimson', alpha=0.8)
        axes[1, i].set_xticks(range(8))
        axes[1, i].set_xticklabels([n[:3] for n in hypergraph.node_labels], rotation=45)
        axes[1, i].set_ylim(0, 1.1)
        if i == 0:
            axes[1, i].set_ylabel('Incorrect\n(Clique Expansion)')

    fig.suptitle('Hypergraph vs Clique-Expanded Diffusion\n(Clique expansion distorts group dynamics)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'hypergraph_diffusion_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_error_accumulation_figure():
    """Generate error accumulation figure."""
    print("Generating error accumulation figure...")

    # Temporal
    temporal_graph = TemporalGraph.spreading_example()
    tensor = temporal_graph.get_temporal_tensor()
    signal_t = np.zeros(5)
    signal_t[0] = 1.0
    temporal_traj, static_traj = temporal_diffusion(tensor, signal_t, alpha=0.5)

    # Hypergraph
    hypergraph = Hypergraph.coauthorship_example()
    H = hypergraph.get_incidence_matrix()
    signal_h = np.zeros(8)
    signal_h[0] = 1.0
    hyper_traj, clique_traj = hypergraph_diffusion(H, signal_h, n_steps=15, alpha=0.4)

    # Compute differences
    temporal_diff = [np.linalg.norm(temporal_traj[t] - static_traj[t]) for t in range(len(temporal_traj))]
    hyper_diff = [np.linalg.norm(hyper_traj[t] - clique_traj[t]) for t in range(len(hyper_traj))]

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(range(len(temporal_diff)), temporal_diff, 'o-', label='Temporal: Correct vs Static',
            color='steelblue', linewidth=2, markersize=8)
    ax.plot(range(len(hyper_diff)), hyper_diff, 's-', label='Hypergraph: Correct vs Clique',
            color='darkorange', linewidth=2, markersize=8)

    ax.set_xlabel('Diffusion Step', fontsize=12)
    ax.set_ylabel('L2 Difference (Correct vs Incorrect)', fontsize=12)
    ax.set_title('Representation Error Accumulates Over Diffusion Steps', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'diffusion_error_accumulation.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_representation_summary_figure():
    """Generate summary figure showing all four graph types."""
    print("Generating representation summary figure...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # Simple graph
    ax = axes[0, 0]
    simple = SimpleGraph.random_erdos_renyi(8, p=0.4, seed=42)
    A = simple.get_adjacency_matrix()
    im = ax.imshow(A, cmap='Blues')
    ax.set_title('Simple Graph\nAdjacency Matrix A', fontweight='bold', fontsize=12)
    ax.set_xlabel('Node j')
    ax.set_ylabel('Node i')
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Bipartite graph
    ax = axes[0, 1]
    bipartite = BipartiteGraph.user_item_example()
    B = bipartite.get_biadjacency_matrix()
    im = ax.imshow(B, cmap='Oranges', aspect='auto')
    ax.set_title('Bipartite Graph\nBiadjacency Matrix B', fontweight='bold', fontsize=12)
    ax.set_xlabel('Items (V)')
    ax.set_ylabel('Users (U)')
    ax.set_xticks(range(4))
    ax.set_xticklabels(['Book', 'Movie', 'Game', 'Music'])
    ax.set_yticks(range(5))
    ax.set_yticklabels(['Alice', 'Bob', 'Carol', 'David', 'Eve'])
    plt.colorbar(im, ax=ax, shrink=0.8)

    # Temporal graph - show one slice
    ax = axes[1, 0]
    temporal = TemporalGraph.contact_network(n_nodes=8, n_timesteps=5, seed=42)
    tensor = temporal.get_temporal_tensor()
    # Show time slices as stacked visualization
    combined = np.zeros((8, 8))
    for t in range(5):
        combined += tensor[t] * (t + 1) / 5
    im = ax.imshow(combined, cmap='Greens')
    ax.set_title('Temporal Graph\nTensor A[t,i,j] (combined view)', fontweight='bold', fontsize=12)
    ax.set_xlabel('Node j')
    ax.set_ylabel('Node i')
    plt.colorbar(im, ax=ax, shrink=0.8, label='Time-weighted')

    # Hypergraph
    ax = axes[1, 1]
    hyper = Hypergraph.coauthorship_example()
    H = hyper.get_incidence_matrix()
    im = ax.imshow(H, cmap='Purples', aspect='auto')
    ax.set_title('Hypergraph\nIncidence Matrix H', fontweight='bold', fontsize=12)
    ax.set_xlabel('Hyperedge (Paper)')
    ax.set_ylabel('Node (Author)')
    ax.set_yticks(range(8))
    ax.set_yticklabels([n[:5] for n in hyper.node_labels])
    plt.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle('Correct Matrix/Tensor Representations for Different Graph Types', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'representation_summary.png', dpi=150, bbox_inches='tight')
    plt.close()


def generate_all_figures():
    """Generate all figures."""
    print("="*60)
    print("Generating figures for graph-representations project")
    print("="*60)

    generate_representation_summary_figure()
    generate_simple_diffusion_figure()
    generate_temporal_comparison_figure()
    generate_bipartite_diffusion_figure()
    generate_hypergraph_comparison_figure()
    generate_error_accumulation_figure()

    print("="*60)
    print(f"All figures saved to: {FIGURES_DIR}")
    print("="*60)


if __name__ == "__main__":
    generate_all_figures()
