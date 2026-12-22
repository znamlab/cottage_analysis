import numpy as np
import pandas as pd
import pytest

from cottage_analysis.analysis.spheres.stimulus_reconstruction import (
    draw_spheres,
    regenerate_frames,
)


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


@pytest.mark.parametrize("supersample", [1, 5])
def test_position_is_unbiased(supersample):
    """Pixel i covers [i, i + 1), as assumed in rf_analysis.find_rf_centers."""
    resolution, depth = 5, 40
    errors = []
    # sweep the sphere over one pixel in both directions
    for d_azi in np.arange(0.25, resolution, 0.5):
        for d_ele in np.arange(0.25, resolution, 0.5):
            true = np.array([60 + d_azi, -2.5 + d_ele])
            frame = _draw(
                _position(*true, depth),
                depth,
                resolution=resolution,
                supersample=supersample,
            )
            azimuth = (np.arange(frame.shape[1]) + 0.5) * resolution - 120
            elevation = (np.arange(frame.shape[0]) + 0.5) * resolution - 40
            found = [
                frame.sum(axis=0) @ azimuth / frame.sum(),
                frame.sum(axis=1) @ elevation / frame.sum(),
            ]
            errors.append(found - true)
    np.testing.assert_allclose(np.mean(errors, axis=0), 0, atol=0.3)


@pytest.mark.parametrize("z", [0, 1, 2, 3])
def test_supersample_keeps_area(z):
    """Coarse frames keep the area of the sphere, even if it is smaller than a pixel."""
    frame = _draw((40, 0, z * 40), 40, resolution=5, supersample=20)
    radius = 5 / np.sqrt(1 + z**2)
    assert frame.sum() * 5**2 == pytest.approx(np.pi * radius**2, rel=0.05)


def test_overlapping_spheres_are_not_summed():
    x, zeros = np.array([40.0, 40.0]), np.zeros(2)
    frame, n_spheres = draw_spheres(x, zeros, zeros, 40, resolution=5, supersample=5)
    assert n_spheres == 2
    single = _draw((40, 0, 0), 40, resolution=5, supersample=5)
    np.testing.assert_array_equal(frame, single)


def test_regenerate_frames_supersample():
    trials_df = pd.DataFrame(
        {
            "imaging_harptime_stim_start": [0.0],
            "imaging_harptime_stim_stop": [10.0],
            "param_log_start": [0],
            "recording_name": ["R0"],  # real trials_df have mixed types
        }
    )
    vs_df = pd.DataFrame({"eye_z": [0.0, 0.0], "monitor_harptime": [0.0, 10.0]})
    params = pd.DataFrame(
        {"HarpTime": [0.5], "Radius": [40.0], "X": [40.0], "Y": [0.0], "Z": [0.0]}
    )
    kwargs = dict(
        frame_times=[1.0],
        trials_df=trials_df,
        vs_df=vs_df,
        param_logger=params,
        resolution=5,
        supersample=5,
    )
    frames = regenerate_frames(output_datatype="float32", **kwargs)
    expected = _draw((40, 0, 0), 40, resolution=5, supersample=5)
    np.testing.assert_allclose(frames[0], expected, rtol=1e-6)
    with pytest.raises(ValueError, match="floating point"):
        regenerate_frames(output_datatype="int16", **kwargs)
