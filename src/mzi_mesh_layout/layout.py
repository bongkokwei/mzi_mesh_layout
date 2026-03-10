"""GDS layout generation for NxN MZI interferometer meshes.

Provides functions to automatically place and route Mach-Zehnder
interferometers in a triangular mesh arrangement, with input/output
coupler arrays and optimised waveguide routing.
"""

import re

import gdsfactory as gf
import numpy as np


def get_bottom_bs_indices(N):
    """Get indices of bottom-row beamsplitters in an NxN interferometer mesh.

    Args:
        N: Number of ports (must be even).

    Returns:
        Array of integer indices for the bottom-row beamsplitters.

    Raises:
        ValueError: If N is odd.
    """
    if N % 2 != 0:
        raise ValueError("N must be even")

    bottom_indices = []

    # Number of beamsplitters in the top triangle of the mesh
    num_top_tri_bs = np.array([2 * ii + 1 for ii in range(int(N / 2))])

    # Start the first index by summing number of BS in the top triangle
    bottom_indices.append(np.sum(num_top_tri_bs[:-1]))

    # Number of beamsplitters in the bottom triangle of the mesh
    num_bot_tri_bs = [2 * ii for ii in range(1, int(N / 2))]

    # Append the diagonal number of BS
    num_bot_tri_bs.append(num_top_tri_bs[-1])

    for ii in num_bot_tri_bs[-1:0:-1]:
        curr_idx = bottom_indices[-1]
        bottom_indices.append(curr_idx + ii)

    return np.int32(bottom_indices)


def match_beamsplitters(BS_list, N):
    """Match beamsplitters by connecting input and output ports based on mode numbers.

    Determines which beamsplitter outputs connect to which beamsplitter
    inputs, based on shared mode indices. Special handling is applied for
    bottom-row beamsplitters where both modes may match.

    Args:
        BS_list: List of Beamsplitter objects (each with mode1 and mode2 attributes).
        N: Number of ports in the interferometer.

    Returns:
        Tuple of (results, port_connections):
            - results: Dict mapping BS indices to their closest matches.
            - port_connections: Dict mapping output port names to input port names.
    """
    results = {}
    port_connections = {}
    bottom_bs = get_bottom_bs_indices(N)

    for i, bs1 in enumerate(BS_list):
        matches = []

        bs1_out_port1 = f"BS{i}_out{bs1.mode1}"
        bs1_out_port2 = f"BS{i}_out{bs1.mode2}"

        for j, bs2 in enumerate(BS_list):
            if j <= i:
                continue

            bs2_in_port1 = f"BS{j}_in{bs2.mode1}"
            bs2_in_port2 = f"BS{j}_in{bs2.mode2}"

            if i in bottom_bs:
                if (bs1.mode1 == bs2.mode1 and bs1.mode2 == bs2.mode2) or (
                    bs1.mode1 == bs2.mode2 and bs1.mode2 == bs2.mode1
                ):
                    if bs1.mode1 > bs1.mode2:
                        port_match = (
                            bs1_out_port1,
                            bs2_in_port1 if bs1.mode1 == bs2.mode1 else bs2_in_port2,
                        )
                    else:
                        port_match = (
                            bs1_out_port2,
                            bs2_in_port1 if bs1.mode2 == bs2.mode1 else bs2_in_port2,
                        )
                elif bs1.mode1 == bs2.mode1:
                    port_match = (bs1_out_port1, bs2_in_port1)
                elif bs1.mode1 == bs2.mode2:
                    port_match = (bs1_out_port1, bs2_in_port2)
                elif bs1.mode2 == bs2.mode1:
                    port_match = (bs1_out_port2, bs2_in_port1)
                elif bs1.mode2 == bs2.mode2:
                    port_match = (bs1_out_port2, bs2_in_port2)
                else:
                    port_match = None
            else:
                if bs1.mode1 == bs2.mode1:
                    port_match = (bs1_out_port1, bs2_in_port1)
                elif bs1.mode1 == bs2.mode2:
                    port_match = (bs1_out_port1, bs2_in_port2)
                elif bs1.mode2 == bs2.mode1:
                    port_match = (bs1_out_port2, bs2_in_port1)
                elif bs1.mode2 == bs2.mode2:
                    port_match = (bs1_out_port2, bs2_in_port2)
                else:
                    port_match = None

            if port_match:
                matches.append((j, bs2, port_match))

        matches.sort(key=lambda x: abs(x[0] - i))

        closest_matches = matches[:2] if len(matches) >= 2 else matches
        results[i] = closest_matches

        for _, _, (out_port, in_port) in closest_matches:
            port_connections[out_port] = in_port

    return results, port_connections


def sort_ports(port_list, port_type="in"):
    """Sort a list of gdsfactory ports by their mode number suffix.

    Args:
        port_list: List of gdsfactory Port objects.
        port_type: Port name prefix to sort by ("in" or "out").

    Returns:
        Sorted list of ports.
    """

    def get_in_number(port):
        in_number = int(port.name.split(port_type)[1])
        return in_number

    sorted_ports = sorted(port_list, key=get_in_number)
    return sorted_ports


def remove_outputs(ports_list, bs_numbers, output_numbers):
    """Remove specific output ports from a port list by BS index and mode number.

    Args:
        ports_list: List of gdsfactory Port objects.
        bs_numbers: List of beamsplitter indices to filter.
        output_numbers: List of output mode numbers to filter.

    Returns:
        Filtered list of ports.
    """
    bs = "|".join(map(str, bs_numbers))
    outputs = "|".join(map(str, output_numbers))
    pattern = f"BS({bs})_out({outputs})"
    return [port for port in ports_list if not re.match(pattern, port.name)]


@gf.cell
def create_mesh_interferometer(
    N: int,
    tunable_BS,
    coupler_array,
    BS_list,
    spacing_x: float = 300,
    spacing_y: float = 100,
    draw_bbox: bool = False,
) -> gf.Component:
    """Create an NxN interferometer mesh layout using tunable MZI beamsplitters.

    Arranges beamsplitters in a triangular mesh pattern (Clements architecture),
    routes waveguides between them, and connects input/output coupler arrays.

    Args:
        N: Number of input/output ports (must be even).
        tunable_BS: A gdsfactory Component for the tunable beamsplitter (MZI).
        coupler_array: A callable (or partial) that returns a coupler array component.
            Must accept `n` (number of ports) and `x_reflection` (bool) arguments.
        BS_list: List of Beamsplitter objects defining the mesh connectivity.
            Typically obtained from ``square_decomposition(U).BS_list``.
        spacing_x: Horizontal spacing between beamsplitters in micrometres.
        spacing_y: Vertical spacing between beamsplitters in micrometres.
        draw_bbox: If True, draw bounding boxes around sub-components for debugging.

    Returns:
        A gdsfactory Component containing the complete mesh interferometer.

    Example::

        from mzi_mesh_layout import random_unitary, square_decomposition
        from mzi_mesh_layout import create_mesh_interferometer
        import gdsfactory as gf
        from functools import partial

        # Define components
        tunable_BS = gf.components.mzi2x2_2x2_phase_shifter(
            delta_length=0, length_y=2, length_x=200,
            straight_x_top="straight_heater_metal",
            splitter="mmi2x2", combiner="mmi2x2",
        ).copy()

        coupler_array = partial(
            gf.components.edge_coupler_array,
            edge_coupler="edge_coupler_silicon",
            pitch=127, text="",
        )

        # Decompose a random unitary
        U = random_unitary(8)
        itf = square_decomposition(U)

        # Generate layout
        mesh = create_mesh_interferometer(
            N=8, tunable_BS=tunable_BS, coupler_array=coupler_array,
            BS_list=itf.BS_list,
            spacing_x=tunable_BS.size_info.width * 1.5,
            spacing_y=127,
        )
        mesh.write_gds("mesh_8x8.gds")
    """
    mesh = gf.Component()

    input_coupler_array = coupler_array(n=N, x_reflection=True)
    output_coupler_array = coupler_array(n=N, x_reflection=False)

    bs_sq_array = gf.Component()
    mode_tracker = np.zeros(N)
    bs_ref = [None for _ in BS_list]

    # Add sub-components to the mesh
    input_coupler_array_ref = mesh << input_coupler_array
    output_coupler_array_ref = mesh << output_coupler_array
    bs_sq_array_ref = mesh << bs_sq_array

    # Place beamsplitters in a triangular arrangement
    for ii, BS in enumerate(BS_list):
        bs_ref[ii] = bs_sq_array << tunable_BS

        x = max(mode_tracker[BS.mode1 - 1], mode_tracker[BS.mode2 - 1])
        y = ((N - BS.mode1) + (N - BS.mode2)) / 2

        bs_ref[ii].move((x * spacing_x, y * spacing_y))

        bs_sq_array.add_port(f"BS{ii}_in{BS.mode2}", port=bs_ref[ii].ports["o1"])
        bs_sq_array.add_port(f"BS{ii}_in{BS.mode1}", port=bs_ref[ii].ports["o2"])
        bs_sq_array.add_port(f"BS{ii}_out{BS.mode1}", port=bs_ref[ii].ports["o3"])
        bs_sq_array.add_port(f"BS{ii}_out{BS.mode2}", port=bs_ref[ii].ports["o4"])

        mode_tracker[BS.mode1 - 1] = x + 1
        mode_tracker[BS.mode2 - 1] = x + 1

    # Route waveguides between beamsplitters
    closest_matches, port_connections = match_beamsplitters(BS_list, N)

    for out_port, in_port in port_connections.items():
        route = gf.routing.route_single_sbend(
            bs_sq_array,
            port1=bs_sq_array.ports[out_port],
            port2=bs_sq_array.ports[in_port],
            cross_section=gf.cross_section.strip,
        )

    # Align components
    bs_sq_array_ref.movex(input_coupler_array.size_info.width + spacing_x / 2)
    bs_sq_array_ref.movey((input_coupler_array_ref.ymax - bs_sq_array_ref.ymax) / 2)
    output_coupler_array_ref.movex(
        bs_sq_array_ref.xmax + spacing_x / 2 + output_coupler_array.size_info.width
    )

    if draw_bbox:
        mesh << gf.components.bbox(bs_sq_array_ref, layer=(2, 0))
        mesh << gf.components.bbox(input_coupler_array_ref, layer=(2, 0))
        mesh << gf.components.bbox(output_coupler_array_ref, layer=(2, 0))

    # Connect input and output coupler arrays
    mesh.add_ports(input_coupler_array_ref.ports, prefix="in")
    mesh.add_ports(output_coupler_array_ref.ports, prefix="out")
    mesh.add_ports(bs_sq_array_ref.ports)

    # Compute indices for input-side beamsplitters
    input_bs_idx = np.zeros(1)
    num_top_tri_bs = np.array([2 * ii + 1 for ii in range(int(N / 2 - 1))])
    input_bs_idx = np.concatenate([input_bs_idx, np.cumsum(num_top_tri_bs)])

    # Compute indices for output-side beamsplitters
    num_bot_tri_bs = np.array([2 * ii for ii in range(int(N / 2 - 1))])
    output_bs_idx = N * (N - 1) / 2 - 1 - np.cumsum(num_bot_tri_bs)
    tmp1 = output_bs_idx[0]
    tmp2 = output_bs_idx[-1]
    output_bs_idx = np.concatenate(
        [
            [tmp1 - 1],
            output_bs_idx,
            [tmp2 - 2 * (N / 2 - 1)],
        ]
    )

    # Match port names
    in_pattern = f"BS({'|'.join(map(str, input_bs_idx.astype(np.int32)))})_in"
    input_ports_mesh = [
        port for port in mesh.get_ports_list() if re.match(in_pattern, port.name)
    ]

    out_pattern = f"BS({'|'.join(map(str, output_bs_idx.astype(np.int32)))})_out"
    output_ports_mesh = [
        port for port in mesh.get_ports_list() if re.match(out_pattern, port.name)
    ]

    input_ports_couplers = [
        port for port in mesh.get_ports_list() if re.match(r"ino\d+", port.name)
    ]

    output_ports_couplers = [
        port for port in mesh.get_ports_list() if re.match(r"outo\d+", port.name)
    ]

    # Route input couplers to mesh
    routes = gf.routing.route_bundle_sbend(
        mesh,
        ports1=input_ports_couplers[::-1],
        ports2=sort_ports(input_ports_mesh, port_type="in"),
        cross_section=gf.cross_section.strip,
        sort_ports=True,
    )

    # Route mesh to output couplers
    sorted_output_mesh = sort_ports(output_ports_mesh, port_type="out")
    removed_output_mesh = remove_outputs(
        sorted_output_mesh,
        [output_bs_idx[0].astype(np.int32), output_bs_idx[-1].astype(np.int32)],
        [2, N - 1],
    )

    routes = gf.routing.route_bundle_sbend(
        mesh,
        ports1=removed_output_mesh,
        ports2=output_ports_couplers[::-1],
        cross_section=gf.cross_section.strip,
        sort_ports=True,
    )

    return mesh
