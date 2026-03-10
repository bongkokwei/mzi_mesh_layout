"""Interferometer simulation and Clements decomposition.

Implements the beamsplitter model and the square (Clements) decomposition
algorithm for universal multiport interferometers.

Reference:
    Clements, W. R., et al. "Optimal design for universal multiport
    interferometers." Optica 3.12 (2016): 1460-1465.
"""

import numpy as np

from .utils import custom_angle, custom_arctan


class Beamsplitter:
    """Defines a beamsplitter for mode transformations.

    The transformation matrix is::

        [ e^{i*phi} * cos(theta)    -sin(theta)        ]
        [ e^{i*phi} * sin(theta)     cos(theta)        ]

    Args:
        mode1: Index of the first mode (1-based).
        mode2: Index of the second mode (1-based).
        theta: Beamsplitter mixing angle.
        phi: Beamsplitter phase.
    """

    def __init__(self, mode1, mode2, theta, phi):
        self.mode1 = mode1
        self.mode2 = mode2
        self.theta = theta
        self.phi = phi
        self.trainable = self._is_trainable()

    def _is_trainable(self):
        """Check if beamsplitter parameters are non-trivial.

        Returns False if both theta and phi are integer multiples of pi.
        """

        def is_pi_multiple(value):
            eps = 1e-10
            return abs(value % np.pi) < eps or abs(value % np.pi - np.pi) < eps

        return not (is_pi_multiple(self.theta) and is_pi_multiple(self.phi))

    def __repr__(self):
        return (
            f"\n Beamsplitter between modes {self.mode1} and {self.mode2}: "
            f"\n Theta angle: {self.theta:.2f} \n Phase: {self.phi:.2f}"
            f"\n Trainable parameters: {self.trainable}"
        )


class Interferometer:
    """An interferometer composed of a sequence of beamsplitters.

    Attributes:
        BS_list: List of Beamsplitter objects.
        output_phases: List of phase shifts for each output mode.
    """

    def __init__(self):
        self.BS_list = []
        self.output_phases = []

    def add_BS(self, BS):
        """Add a beamsplitter to the interferometer."""
        self.BS_list.append(BS)

    def add_phase(self, mode, phase):
        """Add a phase shift to a specific output mode.

        Args:
            mode: Mode index (1-based).
            phase: Phase shift in radians.
        """
        while mode > len(self.output_phases):
            self.output_phases.append(0)
        self.output_phases[mode - 1] = phase

    def count_modes(self):
        """Count the number of modes in the interferometer."""
        return max(max(BS.mode1, BS.mode2) for BS in self.BS_list)

    def calculate_transformation(self):
        """Calculate the unitary matrix representing the interferometer.

        Returns:
            NxN complex unitary matrix.
        """
        N = self.count_modes()
        U = np.eye(N, dtype=np.complex128)

        for BS in self.BS_list:
            T = np.eye(N, dtype=np.complex128)
            T[BS.mode1 - 1, BS.mode1 - 1] = np.exp(1j * BS.phi) * np.cos(BS.theta)
            T[BS.mode1 - 1, BS.mode2 - 1] = -np.sin(BS.theta)
            T[BS.mode2 - 1, BS.mode1 - 1] = np.exp(1j * BS.phi) * np.sin(BS.theta)
            T[BS.mode2 - 1, BS.mode2 - 1] = np.cos(BS.theta)
            U = T @ U

        while len(self.output_phases) < N:
            self.output_phases.append(0)

        D = np.diag(np.exp(1j * np.array(self.output_phases)))
        return D @ U

    def draw(self, show_plot=True):
        """Visualise the interferometer mesh using matplotlib.

        Args:
            show_plot: Whether to display the plot immediately.
        """
        import matplotlib.pyplot as plt

        plt.figure(figsize=(16, 10))
        N = self.count_modes()
        mode_tracker = np.zeros(N)

        for ii in range(N):
            plt.plot((-1, 0), (ii, ii), lw=1, color="blue")

        for ii, BS in enumerate(self.BS_list):
            x = max(mode_tracker[BS.mode1 - 1], mode_tracker[BS.mode2 - 1])
            plt.plot((x + 0.3, x + 1), (N - BS.mode1, N - BS.mode2), lw=2, color="red")
            plt.plot((x, x + 0.3), (N - BS.mode1, N - BS.mode1), lw=1, color="green")
            plt.plot((x, x + 0.3), (N - BS.mode2, N - BS.mode2), lw=1, color="orange")
            plt.plot((x + 0.3, x + 1), (N - BS.mode2, N - BS.mode1), lw=2, color="pink")
            reflectivity = f"BS{ii}: r = {np.cos(BS.theta)**2:.2f}"
            plt.text(
                x + 0.9,
                N - (BS.mode1 + BS.mode2) / 2,
                reflectivity,
                color="green",
                fontsize=7,
            )
            mode_tracker[BS.mode1 - 1] = x + 1
            mode_tracker[BS.mode2 - 1] = x + 1

        max_x = np.max(mode_tracker)
        for ii in range(N):
            plt.plot(
                (mode_tracker[ii], max_x + 1),
                (N - ii - 1, N - ii - 1),
                lw=1,
                color="blue",
            )

        plt.axis("off")
        if show_plot:
            plt.show()


def square_decomposition(U):
    """Decompose a unitary matrix into a mesh of beamsplitters.

    Implements the Clements decomposition algorithm for universal
    multiport interferometers.

    Reference:
        Clements, W. R., et al. "Optimal design for universal multiport
        interferometers." Optica 3.12 (2016): 1460-1465.

    Args:
        U: NxN unitary matrix to decompose.

    Returns:
        Interferometer instance containing the decomposition.
    """
    I = Interferometer()
    N = int(np.sqrt(U.size))
    left_T = []

    for ii in range(N - 1):
        if np.mod(ii, 2) == 0:  # Even layer (forward sweep)
            for jj in range(ii + 1):
                modes = [ii - jj + 1, ii + 2 - jj]
                theta = custom_arctan(
                    U[N - 1 - jj, ii - jj],
                    U[N - 1 - jj, ii - jj + 1],
                )
                phi = custom_angle(
                    U[N - 1 - jj, ii - jj],
                    U[N - 1 - jj, ii - jj + 1],
                )
                invT = np.eye(N, dtype=np.complex128)
                invT[modes[0] - 1, modes[0] - 1] = np.exp(-1j * phi) * np.cos(theta)
                invT[modes[0] - 1, modes[1] - 1] = np.exp(-1j * phi) * np.sin(theta)
                invT[modes[1] - 1, modes[0] - 1] = -np.sin(theta)
                invT[modes[1] - 1, modes[1] - 1] = np.cos(theta)
                U = np.matmul(U, invT)
                I.BS_list.append(Beamsplitter(modes[0], modes[1], theta, phi))
        else:  # Odd layer (backward sweep)
            for jj in range(ii + 1):
                modes = [N + jj - ii - 1, N + jj - ii]
                theta = custom_arctan(
                    U[N + jj - ii - 1, jj],
                    U[N + jj - ii - 2, jj],
                )
                phi = custom_angle(
                    -U[N + jj - ii - 1, jj],
                    U[N + jj - ii - 2, jj],
                )
                T = np.eye(N, dtype=np.complex128)
                T[modes[0] - 1, modes[0] - 1] = np.exp(1j * phi) * np.cos(theta)
                T[modes[0] - 1, modes[1] - 1] = -np.sin(theta)
                T[modes[1] - 1, modes[0] - 1] = np.exp(1j * phi) * np.sin(theta)
                T[modes[1] - 1, modes[1] - 1] = np.cos(theta)
                U = np.matmul(T, U)
                left_T.append(Beamsplitter(modes[0], modes[1], theta, phi))

    for BS in np.flip(left_T, 0):
        modes = [int(BS.mode1), int(BS.mode2)]
        invT = np.eye(N, dtype=np.complex128)
        invT[modes[0] - 1, modes[0] - 1] = np.exp(-1j * BS.phi) * np.cos(BS.theta)
        invT[modes[0] - 1, modes[1] - 1] = np.exp(-1j * BS.phi) * np.sin(BS.theta)
        invT[modes[1] - 1, modes[0] - 1] = -np.sin(BS.theta)
        invT[modes[1] - 1, modes[1] - 1] = np.cos(BS.theta)
        U = np.matmul(invT, U)
        theta = custom_arctan(
            U[modes[1] - 1, modes[0] - 1], U[modes[1] - 1, modes[1] - 1]
        )
        phi = custom_angle(
            U[modes[1] - 1, modes[0] - 1], U[modes[1] - 1, modes[1] - 1]
        )
        invT[modes[0] - 1, modes[0] - 1] = np.exp(-1j * phi) * np.cos(theta)
        invT[modes[0] - 1, modes[1] - 1] = np.exp(-1j * phi) * np.sin(theta)
        invT[modes[1] - 1, modes[0] - 1] = -np.sin(theta)
        invT[modes[1] - 1, modes[1] - 1] = np.cos(theta)
        U = np.matmul(U, invT)
        I.BS_list.append(Beamsplitter(modes[0], modes[1], theta, phi))

    phases = np.diag(U)
    I.output_phases = [np.angle(i) for i in phases]
    return I
