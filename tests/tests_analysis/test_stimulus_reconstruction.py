import numpy as np
import pytest

from cottage_analysis.analysis.spheres.stimulus_reconstruction import draw_spheres


def _position(azimuth, elevation, distance):
    """Bonsai coordinates of a sphere, azimuth is 0 in front and positive clockwise."""
    azi, ele = np.radians(azimuth), np.radians(elevation)
    return distance * np.array(
        [np.sin(azi) * np.cos(ele), np.sin(ele), np.cos(azi) * np.cos(ele)]
    )


def _draw(position, depth, **kwargs):
    x, y, z = (np.array([p], dtype=float) for p in position)
    return draw_spheres(x, y, z, depth, **kwargs)[0]


@pytest.mark.parametrize("depth", [6, 40, 640])
@pytest.mark.parametrize("z", [0, 1])
def test_sphere_diameter_matches_projection(depth, z):
    """Height on screen is the visual angle of a sphere of radius 0.087 * depth."""
    resolution = 0.1
    frame = _draw((depth, 0, z * depth), depth, resolution=resolution, sphere_size=10)
    distance = depth * np.sqrt(1 + z**2)
    expected = 2 * np.degrees(np.arcsin(0.087 * depth / distance))
    assert frame.any(axis=1).sum() * resolution == pytest.approx(expected, abs=0.25)


@pytest.mark.parametrize("elevation", [-30, 0, 20, 30])
def test_sphere_is_round_at_all_elevations(elevation):
    """The outline is stretched in azimuth so that the visual angle is constant."""
    resolution, depth = 0.1, 40
    frame = _draw(_position(60, elevation, depth), depth, resolution=resolution)
    height = frame.any(axis=1).sum() * resolution
    width = frame.any(axis=0).sum() * resolution
    assert height == pytest.approx(10, abs=0.25)
    expected = 2 * np.degrees(
        np.arcsin(np.sin(np.radians(5)) / np.cos(np.radians(elevation)))
    )
    assert width == pytest.approx(expected, abs=0.25)


def test_position_is_unbiased():
    """Pixel i covers [i, i + 1), as assumed in rf_analysis.find_rf_centers."""
    resolution, depth = 5, 40
    errors = []
    # sweep the sphere over one pixel in both directions
    for d_azi in np.arange(0.25, resolution, 0.5):
        for d_ele in np.arange(0.25, resolution, 0.5):
            true = np.array([60 + d_azi, -2.5 + d_ele])
            frame = _draw(_position(*true, depth), depth, resolution=resolution)
            ele_px, azi_px = np.nonzero(frame)
            found = [
                (azi_px.mean() + 0.5) * resolution - 120,
                (ele_px.mean() + 0.5) * resolution - 40,
            ]
            errors.append(found - true)
    np.testing.assert_allclose(np.mean(errors, axis=0), 0, atol=0.3)
