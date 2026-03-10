# MZI Mesh Layout Generator

Automated GDS layout generation for Mach-Zehnder interferometer (MZI) mesh circuits using [gdsfactory](https://gdsfactory.github.io/gdsfactory/).

Given an arbitrary unitary matrix, this package:

1. **Decomposes** it into a mesh of beamsplitters using the [Clements algorithm](https://doi.org/10.1364/OPTICA.3.001460)
2. **Generates** a physical GDS layout with tunable MZI components, waveguide routing, and input/output coupler arrays

## Features

- NxN interferometer mesh layout generation
- Clements square decomposition of unitary matrices
- Automated beamsplitter placement in triangular arrangement
- Optimised waveguide routing with minimal crossings
- Configurable component spacing and PDK integration via gdsfactory
- Abstract mesh visualisation with matplotlib

## Installation

```bash
pip install -e .
```

### Dependencies

- `numpy`, `scipy` — linear algebra and decomposition
- `gdsfactory >= 7.0` — photonic layout generation
- `matplotlib` — visualisation

## Quick Start

```python
from functools import partial
import gdsfactory as gf
from mzi_mesh_layout import random_unitary, square_decomposition, create_mesh_interferometer

# Define your MZI component
tunable_BS = gf.components.mzi2x2_2x2_phase_shifter(
    delta_length=0, length_y=2, length_x=200,
    straight_x_top="straight_heater_metal",
    splitter="mmi2x2", combiner="mmi2x2",
).copy()

# Define coupler arrays
coupler_array = partial(
    gf.components.edge_coupler_array,
    edge_coupler="edge_coupler_silicon",
    pitch=127, text="",
)

# Decompose a random 8x8 unitary
U = random_unitary(8)
itf = square_decomposition(U)

# Generate the GDS layout
mesh = create_mesh_interferometer(
    N=8,
    tunable_BS=tunable_BS,
    coupler_array=coupler_array,
    BS_list=itf.BS_list,
    spacing_x=tunable_BS.size_info.width * 1.5,
    spacing_y=127,
)
mesh.write_gds("mesh_8x8.gds")
```

## API Overview

### Decomposition

| Function / Class | Description |
|---|---|
| `random_unitary(N)` | Generate a Haar-random NxN unitary matrix |
| `square_decomposition(U)` | Decompose unitary into an `Interferometer` (Clements algorithm) |
| `Interferometer` | Container for beamsplitter list; can calculate transformation matrix and draw the mesh |
| `Beamsplitter` | Single beamsplitter with `mode1`, `mode2`, `theta`, `phi` |

### Layout

| Function | Description |
|---|---|
| `create_mesh_interferometer(...)` | Generate a complete GDS layout for an NxN MZI mesh |
| `match_beamsplitters(BS_list, N)` | Determine port-to-port connections between beamsplitters |
| `get_bottom_bs_indices(N)` | Get indices of bottom-row beamsplitters |

## Examples

See [`examples/generate_mesh.py`](examples/generate_mesh.py) for a complete working example.

## Reference

Clements, W. R., et al. "Optimal design for universal multiport interferometers." *Optica* 3.12 (2016): 1460-1465.

## Extracted from

This package was extracted from [optical_neural_network](https://github.com/bongkokwei/optical_neural_network), which implements a full hybrid optical-electronic neural network for MNIST classification. This standalone repo focuses solely on the MZI layout generation functionality.
