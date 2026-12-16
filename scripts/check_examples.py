"""Additional numerical illustrations of Sections 4.2, 5.4 and 6.

These checks use the analytical formulas and leave the paper's datasets unchanged.
"""

import numpy as np


def check_bipartite_adjacency():
    """Apply even basis functions and the first sine to a signal on the centre of P3."""
    adjacency = np.diag(np.ones(2), 1) + np.diag(np.ones(2), -1)
    mu, vectors = np.linalg.eigh(adjacency)
    signal = np.array([0., 1., 0.])

    def filtered(values):
        return vectors @ (values * (vectors.T @ signal))

    for k in range(9):
        np.testing.assert_allclose(filtered(np.cos(k * mu))[[0, 2]], 0., atol=1e-13)
    expected = np.sin(np.sqrt(2)) / np.sqrt(2) * (adjacency @ signal)
    np.testing.assert_allclose(filtered(np.sin(mu)), expected, rtol=1e-12, atol=1e-13)
    print("P3 adjacency: cosine filters stay within the parts. The sine reaches both endpoints.")


def check_saturation():
    """Evaluate the two Fourier bases through depth eight on the P9 Laplacian."""
    mu = 2 - 2 * np.cos(np.pi * np.arange(9) / 9)
    ranks = []
    for depth in range(9):
        phases = np.outer(mu, np.arange(1, depth + 1))
        even = np.column_stack((np.ones(9), np.sqrt(2) * np.cos(phases)))
        full = np.column_stack((even, np.sqrt(2) * np.sin(phases)))
        pair = []
        for matrix in (full, even):
            singular = np.linalg.svd(matrix, compute_uv=False)
            pair.append(int(np.count_nonzero(singular > 1e-12 * singular[0])))
        np.testing.assert_array_equal(pair, [min(9, 2 * depth + 1), depth + 1])
        ranks.append(pair)
    first = np.argmax(np.asarray(ranks) == 9, axis=0)
    print(f"P9 Laplacian: first full rank at L={first[0]} (full) and L={first[1]} (even).")


def check_shared_parameters():
    """Separate edge fits, the joint ellipsoid test and the variable preparation."""
    target = 0.1
    for t in (1., 3.):
        # cos(a) - cos(t/2) sin(a) = sqrt(2) target, with phase -t/2.
        c = np.cos(t / 2)
        a = np.arccos(np.sqrt(2) * target / np.hypot(1., c)) - np.arctan(c)
        mu = np.array([0., t])
        response = (np.cos(a) - np.sin(a) * np.cos(mu - t / 2)) / np.sqrt(2)
        np.testing.assert_allclose(response, target, atol=1e-13, rtol=0.)
    mu = np.array([0., 1., 3.])
    design = np.column_stack((np.ones(3), np.sqrt(2) * np.cos(mu), np.sqrt(2) * np.sin(mu)))
    beta = np.linalg.solve(design, np.full(3, target))
    value = np.dot([2., 4., 4.], beta**2)
    np.testing.assert_allclose(value, 0.02, atol=1e-13, rtol=0.)
    # With W0 = I, the encoded |0> acquires only a global phase before Ry(a).
    a = np.arccos(target)
    states = np.exp(-0.5j * mu[:, None]) * np.array([np.cos(a / 2), np.sin(a / 2)])
    np.testing.assert_allclose(abs(states)**2 @ [1., -1.], target, atol=1e-13, rtol=0.)
    print(f"Both edge fits pass. Joint ellipsoid value {value:.2f} excludes the fixed preparation.")
    print("Variable preparation realizes the common response 0.1.")


if __name__ == "__main__":
    check_bipartite_adjacency()
    check_saturation()
    check_shared_parameters()
