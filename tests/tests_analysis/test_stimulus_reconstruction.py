import numpy as np
import pandas as pd
import pytest

from cottage_analysis.analysis.spheres import spheres
from cottage_analysis.analysis.spheres.stimulus_reconstruction import (
    BINOCULAR_FADE_2025,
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


@pytest.mark.parametrize("supersample", [0, -1, 2.5])
def test_supersample_must_be_a_positive_integer(supersample):
    with pytest.raises(ValueError, match="positive integer"):
        _draw((40, 0, 0), 40, resolution=5, supersample=supersample)


@pytest.mark.parametrize("supersample", [1, 5])
def test_fade_near_straight_ahead(supersample):
    """Contrast is 0 below 0.36 rad from straight ahead and 1 above 0.45 rad."""
    kwargs = dict(resolution=1, supersample=supersample)
    # (sphere elevation, not only azimuth, counts for the angle)
    for angle, elevation, expected in [
        (0.35, 0, 0),
        (0.405, 0, 0.5),
        (0.46, 0, 1),
        (0.405, 15, 0.5),
        (2, 0, 1),
    ]:
        azimuth = np.degrees(np.arccos(np.cos(angle) / np.cos(np.radians(elevation))))
        position = _position(azimuth, elevation, 60)
        full = _draw(position, 40, **kwargs)
        faded = _draw(position, 40, fade_angles=BINOCULAR_FADE_2025, **kwargs)
        assert full.any()
        np.testing.assert_allclose(faded, full * expected, atol=1e-6)


def test_fade_uses_highest_contrast_of_overlapping_spheres():
    # same direction, one sphere hidden by the fade of a closer angle
    a, b = _position(22, 0, 60), _position(27, 0, 60)
    x, y, z = np.stack([a, b], axis=1)
    kwargs = dict(resolution=1, fade_angles=BINOCULAR_FADE_2025)
    both, _ = draw_spheres(x, y, z, 40, **kwargs)
    expected = np.maximum(_draw(a, 40, **kwargs), _draw(b, 40, **kwargs))
    np.testing.assert_allclose(both, expected)


def _single_sphere_recording():
    """trials_df, vs_df and param log of a trial with one sphere at closest approach."""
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
    return trials_df, vs_df, params


@pytest.mark.parametrize(
    "options, dtype",
    [
        ({}, "int16"),
        ({"supersample": 5}, "float32"),
        ({"fade_angles": BINOCULAR_FADE_2025}, "float32"),
    ],
)
def test_regenerate_frames_datatype(options, dtype):
    trials_df, vs_df, params = _single_sphere_recording()
    args = ([1.0], trials_df, vs_df, params)
    frames = regenerate_frames(*args, resolution=5, **options)
    assert frames.dtype == dtype
    expected = _draw((40, 0, 0), 40, resolution=5, **options)
    np.testing.assert_allclose(frames[0], expected, rtol=1e-6)
    if options:
        with pytest.raises(ValueError, match="floating point"):
            regenerate_frames(*args, resolution=5, output_datatype="int16", **options)


@pytest.mark.parametrize(
    "options, dtype",
    [
        ({}, "int16"),
        ({"supersample": 5}, "float32"),
        ({"supersample": 5, "fade_angles": BINOCULAR_FADE_2025}, "float32"),
    ],
)
def test_regenerate_frames_all_recordings_passes_options(monkeypatch, options, dtype):
    trials_df, vs_df, params = _single_sphere_recording()
    # sphere in the fade zone
    params[["X", "Y", "Z"]] = [_position(23, 0, 100)]
    vs_df["OriginalSize"] = 0.087
    imaging_df = pd.DataFrame({"imaging_harptime": [1.0]})
    recording = pd.Series({"protocol": "SpheresPermTubeReward"})
    recordings = pd.DataFrame({"name": ["S_R1_SpheresPermTubeReward"]})
    monkeypatch.setattr(spheres.flz, "get_entity", lambda **kw: {"id": "s"})
    monkeypatch.setattr(spheres.flz, "get_entities", lambda **kw: recordings)
    monkeypatch.setattr(
        spheres,
        "_process_single_recording_for_session",
        lambda *a, **kw: (vs_df, imaging_df, trials_df, params, recording, None),
    )
    frames, _ = spheres.regenerate_frames_all_recordings(
        "S", flexilims_session=object(), resolution=5, **options
    )
    assert frames.dtype == dtype
    expected = _draw(_position(23, 0, 100), 40, resolution=5, **options)
    np.testing.assert_allclose(frames[0], expected, rtol=1e-6)
