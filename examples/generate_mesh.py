"""Example: Generate an NxN MZI mesh interferometer GDS layout.

This script demonstrates the full workflow:
1. Generate a random unitary matrix
2. Decompose it into beamsplitters (Clements algorithm)
3. Visualise the abstract interferometer mesh
4. Generate a physical GDS layout with gdsfactory components
"""

import os
from functools import partial

import gdsfactory as gf

gf.gpdk.PDK.activate()

from mzi_mesh_layout import (
    create_mesh_interferometer,
    random_unitary,
    square_decomposition,
)


def main():
    # --- Configuration ---
    num_modes = 16  # N must be even and > 2

    # --- Step 1: Define gdsfactory components ---
    tunable_BS = gf.components.mzi2x2_2x2_phase_shifter(
        delta_length=0,
        length_y=2,
        length_x=200,
        straight_x_top="straight_heater_metal",
        splitter="mmi2x2",
        combiner="mmi2x2",
        cross_section=gf.cross_section.strip,
    ).copy()

    coupler_array = partial(
        gf.components.edge_coupler_array,
        edge_coupler="edge_coupler_silicon",
        pitch=127,
        text="",
    )

    # --- Step 2: Decompose a random unitary ---
    U = random_unitary(num_modes)
    itf = square_decomposition(U)

    # Optional: visualise the abstract mesh
    itf.draw(show_plot=True)

    # --- Step 3: Generate GDS layout ---
    mesh = create_mesh_interferometer(
        N=num_modes,
        tunable_BS=tunable_BS,
        coupler_array=coupler_array,
        BS_list=itf.BS_list,
        spacing_x=tunable_BS.size_info.width * 1.5,
        spacing_y=127,
        draw_bbox=False,
    )

    # --- Step 4: Save and display ---
    os.makedirs("./output", exist_ok=True)
    gds_path = f"./output/mesh_{num_modes}x{num_modes}.gds"
    mesh.write_gds(gds_path)
    print(f"GDS written to {gds_path}")

    mesh.plot(show_labels=True)


if __name__ == "__main__":
    main()
