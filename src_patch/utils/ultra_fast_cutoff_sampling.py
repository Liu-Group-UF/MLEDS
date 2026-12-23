# Copyright (c) 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 - Patent Rights - Ownership by the Contractor (May 2014).

import numpy as np
try:
    import torch
except ImportError:
    torch = None
from typing import Tuple, Dict
from numpy.random import default_rng


class UltraFastCutoffProbesampler:
    """
    Ultra-fast selective probe sampling using density cutoff filtering.
    
    Key optimizations:
    1. In-memory caching only (no file I/O)
    2. No expensive hashing - use grid shape + density stats as key
    3. Direct numpy operations with minimal overhead
    4. Reuse valid indices across similar structures
    """
    
    def __init__(self, 
                 density_cutoff: float = 1e-5,
                 random_seed: int = 42):
        """
        Initialize ultra-fast cutoff-based selective probe sampler.
        
        Args:
            density_cutoff: Minimum density threshold for including grid points
            random_seed: Random seed for reproducible sampling
        """
        self.density_cutoff = density_cutoff
        self.rng = default_rng(random_seed)
        
        # In-memory cache: shape_key -> valid_indices
        self._cache = {}
        self._cache_hits = 0
        self._cache_misses = 0
        
    def _get_fast_cache_key(self, density: np.ndarray) -> str:
        """Generate ultra-fast cache key using grid shape and basic statistics."""
        shape = density.shape[:3]  # Only spatial dimensions
        
        # Quick statistics without full array processing
        if len(density.shape) == 4:  # spin case
            total_charge = float(np.sum(np.abs(density)))
        else:
            total_charge = float(np.sum(np.abs(density)))
            
        # Use grid shape + total charge as cache key (much faster than hashing)
        return f"{shape[0]}_{shape[1]}_{shape[2]}_{total_charge:.2e}_{self.density_cutoff}"
    
    def _compute_valid_indices_fast(self, density: np.ndarray) -> np.ndarray:
        """
        Ultra-fast computation of valid indices using vectorized operations.
        """
        # Handle spin density case
        if len(density.shape) == 4:
            charge = np.sum(np.abs(density), axis=-1)
        else:
            charge = np.abs(density)
        
        # Single vectorized operation to find valid indices
        valid_mask = charge.ravel() >= self.density_cutoff
        valid_indices = np.where(valid_mask)[0]
        
        return valid_indices
    
    def sample_probes(self, 
                     grid_pos: np.ndarray, 
                     density: np.ndarray, 
                     num_probes: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Ultra-fast probe sampling using in-memory caching and optimized operations.
        
        Args:
            grid_pos: Grid positions [nx, ny, nz, 3]
            density: Charge density [nx, ny, nz] or [nx, ny, nz, nspin]
            num_probes: Number of probe points to sample
            
        Returns:
            Tuple of (selected_positions, selected_targets)
        """
        # Try to get valid indices from in-memory cache
        cache_key = self._get_fast_cache_key(density)
        valid_indices = self._cache.get(cache_key)
        
        if valid_indices is None:
            # Cache miss - compute and store
            valid_indices = self._compute_valid_indices_fast(density)
            self._cache[cache_key] = valid_indices
            self._cache_misses += 1
        else:
            self._cache_hits += 1
        
        # Check if we have enough valid indices
        num_valid = len(valid_indices)
        if num_valid == 0:
            # Fallback: use all points if no valid ones found
            total_points = np.prod(density.shape[:3])
            valid_indices = np.arange(total_points)
            num_valid = total_points
        
        # Fast random sampling
        num_probes_actual = min(num_probes, num_valid)
        
        if num_probes_actual <= num_valid:
            # Sample without replacement using fast method
            selected_valid_positions = self.rng.choice(
                num_valid, size=num_probes_actual, replace=False
            )
        else:
            # Sample with replacement
            selected_valid_positions = self.rng.choice(
                num_valid, size=num_probes_actual, replace=True
            )
        
        # Map back to original indices
        selected_indices = valid_indices[selected_valid_positions]
        
        # Extract positions and targets efficiently
        grid_pos_flat = grid_pos.reshape(-1, 3)
        probe_positions = grid_pos_flat[selected_indices]
        
        if len(density.shape) == 4:  # spin density
            density_flat = density.reshape(-1, density.shape[-1])
        else:
            density_flat = density.reshape(-1)
        
        probe_targets = density_flat[selected_indices]
        
        return probe_positions, probe_targets
    
    def get_cache_stats(self) -> Dict:
        """Get cache performance statistics."""
        return {
            'cache_size': len(self._cache),
            'cache_hits': self._cache_hits,
            'cache_misses': self._cache_misses,
            'hit_rate': self._cache_hits / max(1, self._cache_hits + self._cache_misses)
        }


class FastCutoffSelectiveGraphConstructor:
    """
    Ultra-fast graph constructor using cutoff-based selective probe sampling.
    
    Optimizations:
    - In-memory caching only
    - Minimal computational overhead
    - Reuse of computed valid indices
    """
    
    def __init__(self, 
                 base_constructor,
                 density_cutoff: float = 1e-5,
                 random_seed: int = 42):
        """
        Initialize ultra-fast selective graph constructor.
        
        Args:
            base_constructor: Base graph constructor instance
            density_cutoff: Minimum density threshold
            random_seed: Random seed for sampling
        """
        self.base_constructor = base_constructor
        self.sampler = UltraFastCutoffProbesampler(
            density_cutoff, random_seed
        )
        
    def __call__(self, density, atoms, grid_pos):
        """
        Construct graph using ultra-fast cutoff-based selective probe sampling.
        """
        # Use ultra-fast selective sampling if num_probes is specified
        if self.base_constructor.num_probes is not None:
            probe_pos, probe_target = self.sampler.sample_probes(
                grid_pos, density, self.base_constructor.num_probes
            )
        else:
            # Fall back to base constructor sampling
            probe_pos, probe_target = self.base_constructor.sample_probes(grid_pos, density)
        
        # Use base constructor to build the graph structure
        graph_dict = self.base_constructor.atoms_and_probes_to_graph(atoms, probe_pos)
        
        # Update with probe information using base constructor's default type
        default_type = self.base_constructor.default_type
        if torch is not None:
            graph_dict.update(
                probe_target=torch.tensor(probe_target, dtype=default_type),
                num_nodes=torch.tensor(graph_dict["nodes"].shape[0]),
                num_atom_edges=torch.tensor(graph_dict["atom_edges"].shape[0]),
                num_probes=torch.tensor(probe_target.shape[0]),
                num_probe_edges=torch.tensor(graph_dict["probe_edges"].shape[0]),
                probe_xyz=torch.tensor(probe_pos, dtype=default_type),
                atom_xyz=torch.tensor(atoms.get_positions(), dtype=default_type),
                cell=torch.tensor(np.array(atoms.get_cell()), dtype=default_type),
            )
        else:
            # Fallback without torch tensors
            graph_dict.update(
                probe_target=probe_target,
                num_nodes=graph_dict["nodes"].shape[0],
                num_atom_edges=graph_dict["atom_edges"].shape[0],
                num_probes=probe_target.shape[0],
                num_probe_edges=graph_dict["probe_edges"].shape[0],
                probe_xyz=probe_pos,
                atom_xyz=atoms.get_positions(),
                cell=np.array(atoms.get_cell()),
            )
        
        return graph_dict
    
    def get_cache_stats(self):
        """Get cache performance statistics from the sampler."""
        return self.sampler.get_cache_stats()
        
        return graph_dict
