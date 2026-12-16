import numpy as np
import pytest
from regional_mom6.utils import earth_to_grid, rotate

V1 = np.zeros((2, 4, 3))
V2 = np.zeros((2, 4, 3))
true_V1dotV2 = np.zeros((2, 4))

for i in np.arange(2):
    for j in np.arange(4):
        sum = 0
        for k in np.arange(3):
            V1[i, j, k] = -1.0 * np.array(2 * i - 3 * j + 2 * k)
            V2[i, j, k] = 1.0 * np.array(i + j + k + 1)
            sum += -(2 * i - 3 * j + 2 * k) * (i + j + k + 1)
            true_V1dotV2[i, j] = float(sum)


@pytest.mark.parametrize(
    ("angle_dx", "east_north", "expected"),
    [
        (0.0, (1.0, 0.0), (1.0, 0.0)),
        # grid x-axis pointing north: east is the grid's -y direction, north its +x direction
        (90.0, (1.0, 0.0), (0.0, -1.0)),
        (90.0, (0.0, 1.0), (1.0, 0.0)),
        # grid x-axis pointing north-east
        (45.0, (1.0, 1.0), (np.sqrt(2.0), 0.0)),
    ],
)
def test_earth_to_grid(angle_dx, east_north, expected):
    """Eastward/northward components are projected onto the grid axes, whose x-axis is
    at angle_dx counter-clockwise from east."""
    u, v = earth_to_grid(np.array(east_north[0]), np.array(east_north[1]), angle_dx)
    np.testing.assert_allclose([u, v], expected, atol=1e-12)


def test_earth_to_grid_inverts_rotate():
    """rotate() by angle_dx (grid -> earth) undoes earth_to_grid."""
    u, v, angle = np.array([0.3, -1.2]), np.array([0.7, 0.4]), np.array([30.0, -120.0])
    ug, vg = earth_to_grid(u, v, angle)
    np.testing.assert_allclose(rotate(ug, vg, np.radians(angle)), [u, v], atol=1e-12)
