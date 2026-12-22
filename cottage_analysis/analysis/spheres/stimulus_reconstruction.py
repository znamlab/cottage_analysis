from functools import partial
import numpy as np
from tqdm import tqdm

print = partial(print, flush=True)

# Angle from straight ahead (degrees) below which spheres are invisible and above which
# they are fully visible, in the recordings made since February 2025 (0.36 and 0.45 rad
# in `CreateFadingInOut.cs` of vis-stim-depth). In older recordings spheres only fade
# with time, wherever they are on the screen.
BINOCULAR_FADE_2025 = (np.degrees(0.36), np.degrees(0.45))


def cartesian_to_spherical(x, y, z):
    """Transform cartesian X, Y, Z bonsai coordinate to spherical

    Args:
        x (np.array): x position from bonsai. Positive is to the right of the mouse
        y (np.array): y position from bonsai. Positive is above the mouse
        z (np.array): z position from bonsai. Positive is in front of the mouse

    Returns:
        radius (np.array): radius, same unit as x,y,z
        azimuth (np.array): azimuth angle in trigonometric coordinates (0 is to the
                            right of the mouse, positive is counterclockwise, towards
                            the nose)
        elevation (np.array): elevation angle. 0 is in front of the mouse, positive
                              towards the top.
    """
    radius = np.sqrt(x**2 + y**2 + z**2)
    azimuth = np.arctan2(z, x)
    elevation = np.arctan2(y, np.sqrt(x**2 + z**2))

    azimuth = np.degrees(azimuth)
    elevation = np.degrees(elevation)
    return radius, azimuth, elevation


def _unit_vectors(azimuth, elevation):
    """Unit vectors pointing to azimuth (0 in front, clockwise) and elevation (radians)

    Args:
        azimuth (np.array): azimuths, 1D
        elevation (np.array): elevations, same shape as azimuth

    Returns:
        vectors (np.array): x (right), y (up), z (front) directions, (n, 3)
    """
    return np.stack(
        [
            np.sin(azimuth) * np.cos(elevation),
            np.sin(elevation),
            np.cos(azimuth) * np.cos(elevation),
        ],
        axis=1,
    )


def draw_spheres(
    sphere_x,
    sphere_y,
    sphere_z,
    depth,
    resolution=0.1,
    sphere_size=10,
    azimuth_limits=(-120, 120),
    elevation_limits=(-40, 40),
    supersample=1,
    fade_angles=None,
):
    """Recreate stimulus for a single frame from corrected sphere position

    Given the positions of the spheres relative to the mouse and the corridor depth,
    recreate a single frame

    Pixel `i` covers `[i, i + 1) * resolution` from the lower limit of the display. By
    default it is sampled at its centre only, and spheres smaller than a pixel can fall
    between samples. With `supersample` > 1, it is sampled on a regular grid of
    `supersample` x `supersample` points and the output is the fraction of these points
    covered by spheres.

    With `fade_angles`, spheres near straight ahead are grey as in the stimulus: the
    value of a sphere is its contrast, 0 below the first angle and increasing linearly to
    1 at the second. Where spheres overlap, the highest contrast is used.

    Args:
        sphere_x (np.array): X positions for all spheres on the frame
        sphere_y (np.array): Y positions for all spheres on the frame
        sphere_z (np.array): Z positions for all spheres on the frame
        depth (float): Depth for that corridor. Used for size adjustement
        resolution (float): size of a pixel in degrees
        sphere_size (float): diameter of a sphere at closest approach, in degrees
        azimuth_limits ([float, float]): Minimum and maximum azimuth of the display
        elevation_limits ([float, float]): Minimum and maximum elevation of the display
        supersample (int): number of samples per pixel along each axis. Defaults to 1.
        fade_angles ([float, float]): angles from straight ahead (degrees) at which
            spheres start to appear and are fully visible, e.g. `BINOCULAR_FADE_2025`.
            Defaults to None, all spheres are fully visible.

    Returns:
        virtual_screen (np.array): an array of [elevation, azimuth] with spheres added.
            Boolean if `supersample` is 1 and `fade_angles` is None, otherwise mean
            sphere contrast in each pixel (fraction covered if there is no fade).
        n_spheres (int): number of spheres with their centre on the screen.

    """

    if not isinstance(supersample, (int, np.integer)) or supersample < 1:
        raise ValueError(f"supersample must be a positive integer, not {supersample!r}")

    radius, azimuth, elevation = cartesian_to_spherical(sphere_x, sphere_y, sphere_z)
    # we switch from trigo circle, counterclockwise with 0 on the right to azimuth,
    # clockwise with 0 in front
    az_compas = np.mod(-(azimuth - 90), 360)
    az_compas[az_compas > 180] = az_compas[az_compas > 180] - 360

    # now prepare output
    azi_n = int((azimuth_limits[1] - azimuth_limits[0]) / resolution)
    ele_n = int((elevation_limits[1] - elevation_limits[0]) / resolution)

    # find if the sphere is on the screen, that means in the -120 +120 azimuth range
    in_screen = (az_compas > azimuth_limits[0]) & (az_compas < azimuth_limits[1])
    # and in the -40, 40 elevation range
    in_screen = in_screen & (
        (elevation > elevation_limits[0]) & (elevation < elevation_limits[1])
    )
    if not np.any(in_screen):
        return None, 0

    if np.any(radius[in_screen] < depth * 0.95):  # allow 5% of rounding error
        raise ValueError("Radius values are too small compared to depth")
    # `sphere_size` is a diameter, we need the angular radius
    angular_radius = np.radians(depth / radius[in_screen] * sphere_size / 2)

    # A pixel is in a sphere if the angle between their directions is less than the
    # angular radius. Distances in azimuth/elevation would make spheres too narrow away
    # from the horizon, where a degree of azimuth is less than a degree of visual angle.
    step = resolution / supersample
    azi_px = azimuth_limits[0] + (np.arange(azi_n * supersample) + 0.5) * step
    ele_px = elevation_limits[0] + (np.arange(ele_n * supersample) + 0.5) * step
    azi_px, ele_px = np.radians(azi_px), np.radians(ele_px)
    azi_px, ele_px = np.meshgrid(azi_px, ele_px)
    pixels = _unit_vectors(azi_px.reshape(-1), ele_px.reshape(-1))
    spheres = _unit_vectors(
        np.radians(az_compas[in_screen]), np.radians(elevation[in_screen])
    )
    ok = pixels @ spheres.T >= np.cos(angular_radius)
    if fade_angles is None:
        frame = np.any(ok, axis=1)
    else:
        start, stop = fade_angles
        # z component of the unit vector is the cosine of the angle from straight ahead
        angle = np.degrees(np.arccos(np.clip(spheres[:, 2], -1, 1)))
        contrast = np.clip((angle - start) / (stop - start), 0, 1)
        frame = np.max(ok * contrast, axis=1)
    # When plotting output, the origin (for lowest azimuth and elevation) is at lower left
    frame = frame.reshape((ele_n * supersample, azi_n * supersample))
    if supersample > 1:
        frame = frame.reshape(ele_n, supersample, azi_n, supersample).mean(axis=(1, 3))
    return frame, np.sum(in_screen)


def find_valid_frames(frame_times, trials_df, verbose=True):
    """Find frame numbers that are valid (not gray period, or not before or after the
    imaging frames) and used for regenerating sphere stimuli.

    Args:
        frame_times (np.array): Array of time at which the frame should be regenerated
        trials_df (pd.DataFrame): Dataframe contains information for each trial.
        verbose (bool, optional): Print information. Defaults to True.

    Returns:
        frame_indices (np.array): Array of valid frame indices.
    """
    # for frames before and after the protocol, keep them 0s
    before = frame_times < trials_df.imaging_harptime_stim_start.iloc[0]
    after = frame_times > trials_df.imaging_harptime_stim_stop.iloc[-1]
    if verbose:
        print(
            "Ignoring %d frames before and %d after the stimulus presentation"
            % (np.sum(before), np.sum(after))
        )
    valid_frames = ~before & ~after

    trial_index = (
        trials_df.imaging_harptime_stim_start.searchsorted(frame_times, side="right")
        - 1
    )
    trial_index = np.clip(trial_index, 0, len(trials_df) - 1)
    trial_end = trials_df["imaging_harptime_stim_stop"].iloc[trial_index].values
    grey_time = frame_times - trial_end > 0
    if verbose:
        print(
            "Ignoring %d frames in grey inter-trial intervals"
            % np.sum(grey_time & valid_frames)
        )
    valid_frames = valid_frames & (~grey_time)
    frame_indices = np.where(valid_frames)[0]

    return frame_indices


def regenerate_frames(
    frame_times,
    trials_df,
    vs_df,
    param_logger,
    time_column="HarpTime",
    resolution=1,
    sphere_size=10,
    azimuth_limits=(-120, 120),
    elevation_limits=(-40, 40),
    verbose=False,
    output_datatype=None,
    output=None,
    return_sphere_number=False,
    separate_depths=None,
    supersample=1,
    fade_angles=None,
):
    """Regenerate frames of sphere stimulus

    `frame_times` is usually the imaging frame time, not the monitor frame time.


    Args:
        frame_times (np.array): Array of time at which the frame should be regenerated.
        trials_df (pd.DataFrame): Dataframe contains information for each trial.
        vs_df (pd.DataFrame): Dataframe containing mouse position information for each
            monitor frame.
        param_logger (pd.DataFrame): Params saved by Bonsai logger
        time_column (str): Name of the column containing timing information in
            dataframes (Default: 'HarpTime')
        resolution (float): size of a pixel in degrees
        sphere_size (float): diameter of a sphere at closest approach, in degrees
        azimuth_limits ([float, float]): Minimum and maximum azimuth of the display
        elevation_limits ([float, float]): Minimum and maximum elevation of the display
        verbose (bool): Print information
        output_datatype (type): datatype of the output. Use bool to have binary
            sphere/no sphere output. Not used if output is provided. Defaults to None,
            "float32" if frames are not binary (`supersample` > 1 or `fade_angles`),
            "int16" otherwise.
        output (np.array): Array to add output. Will be done inplace
        return_sphere_number (bool): If True, return the number of spheres on screen for
            each frame. Defaults to False.
        separate_depths (list): List of depths to separate. If None, all depths are
            put on the same frame. Defaults to None.
        supersample (int): number of samples per pixel along each axis, see
            `draw_spheres`. If more than 1, the output is the fraction of each pixel
            covered by spheres and must have a floating point datatype. Defaults to 1.
        fade_angles ([float, float]): fade of the spheres near straight ahead, see
            `draw_spheres`. Also needs a floating point datatype. Defaults to None.

    Returns:
        virtual_screen (np.array): an array of [elevation, azimuth] with spheres added.
    """
    frame_times = np.array(frame_times, ndmin=1)
    mouse_pos_cm = (
        vs_df["eye_z"].values * 100
    )  # (np.array): position of the mouse in cm
    mouse_pos_time = vs_df[
        "monitor_harptime"
    ].values  # (np.array): time of each mouse_pos_cm sample

    out_shape = (
        len(frame_times),
        int((elevation_limits[1] - elevation_limits[0]) / resolution),
        int((azimuth_limits[1] - azimuth_limits[0]) / resolution),
    )
    if separate_depths is not None:
        ndepths = len(separate_depths)
        out_shape = (ndepths,) + out_shape
    is_binary = supersample == 1 and fade_angles is None
    if output_datatype is None:
        output_datatype = "int16" if is_binary else "float32"
    dtype = np.dtype(output_datatype) if output is None else output.dtype
    if not is_binary and not np.issubdtype(dtype, np.floating):
        raise ValueError(
            "Output must be floating point with supersample > 1 or fade_angles"
        )
    if output is None:
        output = np.zeros(out_shape, dtype=dtype)
    else:
        assert output.shape == out_shape
    if return_sphere_number:
        if separate_depths is not None:
            n_spheres_per_frame = np.zeros(
                (len(separate_depths), len(frame_times)), dtype=int
            )
        else:
            n_spheres_per_frame = np.zeros(len(frame_times), dtype=int)
    # Find frame indices that are not grey and within the imaging time.
    assert trials_df.imaging_harptime_stim_start.is_monotonic_increasing
    trial_index = (
        trials_df.imaging_harptime_stim_start.searchsorted(frame_times, side="right")
        - 1
    )
    trial_index = np.clip(trial_index, 0, len(trials_df) - 1)
    frame_indices = find_valid_frames(frame_times, trials_df, verbose=verbose)
    # If the imaging frame is after the last found monitor frame, we cannot find the
    # position of the mouse for that frame. We will assume that the frame is gray
    # and use the last found position for the searchsorted to avoid crashing.
    delayed_frame = np.where(frame_times > mouse_pos_time[-1])[0]
    if len(delayed_frame) > 0:
        if verbose:
            print(
                f"WARNING: {len(delayed_frame)} imaging frames are after the last found "
                + "monitor frame.\nWe will assume that they are gray."
            )
        frame_indices = frame_indices[
            : np.searchsorted(frame_indices, delayed_frame[0])
        ]
        frame_times[delayed_frame] = frame_times[delayed_frame[0] - 1]
    mouse_position = mouse_pos_cm[mouse_pos_time.searchsorted(frame_times)]

    # now process the valid frames
    log_ends = param_logger[time_column].searchsorted(frame_times)
    for frame_index in tqdm(frame_indices):
        # find the trial in which the frame is
        corridor = trials_df.loc[int(trial_index[frame_index])]
        # load the logger from trial start until the time of the frame. This is the list
        # of all the spheres as they appear. Some/most of the spheres might already be
        # far behind the mouse.
        full_logger = param_logger.iloc[
            corridor.param_log_start : np.max(
                [log_ends[frame_index], corridor.param_log_start + 1]
            )
        ]
        depth_col = "Radius" if "Radius" in full_logger.columns else "Depth"
        for depth, logger in full_logger.groupby(depth_col):
            if separate_depths is not None:
                if depth == -9999:
                    continue
                idepth = separate_depths.index(depth)
            # remove the spheres that are behind the mouse
            if "Radius" in logger.columns:
                logger = logger[logger.Radius > 0]
            elif "Depth" in logger.columns:
                logger = logger[logger.Depth > 0]
            else:
                raise ValueError("Neither Radius nor Depth in param_logger columns")
            sphere_coordinates = np.array(logger[["X", "Y", "Z"]].values, dtype=float)
            sphere_coordinates[:, 2] = (
                sphere_coordinates[:, 2] - mouse_position[frame_index]
            )

            this_frame, n_on_screen = draw_spheres(
                sphere_x=sphere_coordinates[:, 0],
                sphere_y=sphere_coordinates[:, 1],
                sphere_z=sphere_coordinates[:, 2],
                depth=depth,
                resolution=float(resolution),
                sphere_size=float(sphere_size),
                azimuth_limits=np.array(azimuth_limits, dtype=float),
                elevation_limits=np.array(elevation_limits, dtype=float),
                supersample=supersample,
                fade_angles=fade_angles,
            )
            if return_sphere_number:
                if separate_depths is not None:
                    n_spheres_per_frame[idepth, frame_index] = n_on_screen
                else:
                    n_spheres_per_frame[frame_index] = n_on_screen

            if this_frame is None:
                if verbose:
                    # Some frames are not reconstructed. This is likely due to the fact that
                    # that the trial just started and sphere had not time to appear. We will
                    # complain only if at least 10ms have passed since the start of the trial.
                    trial_start = corridor.imaging_harptime_stim_start
                    t2start = frame_times[frame_index] - trial_start
                    if verbose and (n_on_screen == 0) and (t2start > 0.01):
                        print(
                            f"Warning: failed to reconstruct frame {frame_index}"
                            + f" ({n_on_screen} spheres on screen, {t2start:.3f}s after trial start)"
                        )
                # 0 in case output was provided
                if separate_depths is not None:
                    output[idepth, frame_index] *= 0
                else:
                    output[frame_index] *= 0
            elif separate_depths is not None:
                output[idepth, frame_index] = this_frame.astype(output.dtype)
            else:
                output[frame_index] = this_frame.astype(output.dtype)
    if return_sphere_number:
        return output, n_spheres_per_frame
    return output
