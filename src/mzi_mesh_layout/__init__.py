"""MZI Mesh Layout Generator

Automated generation of GDS layouts for Mach-Zehnder interferometer (MZI) meshes,
implementing the Clements decomposition for universal multiport interferometers.

Features:
- NxN interferometer mesh layout generation using gdsfactory
- Clements square decomposition of unitary matrices
- Automated beamsplitter placement and waveguide routing
- Configurable component spacing and PDK integration
"""

__version__ = "0.1.0"

from .interferometer import (
    Beamsplitter,
    Interferometer,
    square_decomposition,
)

from .utils import (
    random_unitary,
    fidelity,
)

from .layout import (
    create_mesh_interferometer,
    match_beamsplitters,
    get_bottom_bs_indices,
    sort_ports,
)

__all__ = [
    # Interferometer decomposition
    "Beamsplitter",
    "Interferometer",
    "square_decomposition",
    # Utilities
    "random_unitary",
    "fidelity",
    # Layout generation
    "create_mesh_interferometer",
    "match_beamsplitters",
    "get_bottom_bs_indices",
    "sort_ports",
]
