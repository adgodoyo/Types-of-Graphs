"""
Matrix and tensor representations for different graph types.
"""

from .adjacency import AdjacencyMatrix
from .block_adjacency import BlockAdjacencyMatrix
from .temporal_tensor import TemporalTensor
from .incidence_matrix import IncidenceMatrix

__all__ = ['AdjacencyMatrix', 'BlockAdjacencyMatrix', 'TemporalTensor', 'IncidenceMatrix']
