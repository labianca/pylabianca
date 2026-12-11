import numpy as np

from .utils import (
    _get_trial_boundaries, _deal_with_picks, find_index, parse_sub_ses)
from .utils.xarr import (
    _ensure_queryable_xarray, find_nested_dims, _inherit_metadata,
    assign_session_coord)
from .utils.validate import _validate_xarray_for_aggregation, has_numbagg


def _symmetric_window_samples(winlen, sfreq):
    '''Returns a symmetric window of given length.'''
    half_len_smp = int(np.round(winlen / 2 * sfreq))
    win_smp = np.arange(-half_len_smp, half_len_smp + 1)
    return win_smp, half_len_smp


def _gauss_kernel_samples(window, gauss_sd):
    '''Returns a gaussian kernel given window and sd in samples.'''
    from scipy.stats.distributions import norm

    kernel = norm(loc=0, scale=gauss_sd)
    kernel = kernel.pdf(window)
    return kernel


# ENH: speed up with numba sometime
# ENH: allow for asymmetric windows (like in fieldtrip)
def spike_centered_windows(spk, arr, pick=None, time=None, sfreq=None,
                           winlen=0.1):
    '''Cut out windows from signal centered on spike times.

    Parameters
    ----------
    spk : pylabianca.SpikeEpochs
        Spike epochs object.
    arr : np.ndarray | xarray.DataArray | mne.Epochs
        Array with the signal to be cut out. The dimensions should be
        ``n_trials x n_channels x n_times``.
    pick : int | str
        Cell providing spikes centering windows.
    time : None | str | np.ndarray
        Time information for ``arr`` input:

        * if ``arr`` is an ``np.ndarray`` then ``time`` should be an array
          of time points for each sample of the time dimension.
        * if ``arr`` is an ``xarray.DataArray`` then ``time`` can be either
          a name of the time dimension or ``None`` - in the latter case the
          time coordinates are taken from ``'time'`` coordinate of ``arr``.
        * if ``arr`` is an ``mne.Epochs`` object then ``time`` is ignored.
    sfreq : float | None
        Sampling frequency. Inferred from analog signal time dimension if not
        provided (or taken from ``.info['sfreq']`` if ``arr`` is ``mne.Epochs``
        ).
    winlen : float
        Window length in seconds. This is the full window length: a window
        length of ``0.1`` means that the window will start 0.05 seconds before
        and end 0.05 seconds after the spike time. Defaults to ``0.1``.

    Returns
    -------
    spike_centered : xarray.DataArray
        Spike-centered windows. ``n_spikes x n_channels x n_times``.
    '''
    import xarray as xr

    # check inputs
    picks = _deal_with_picks(spk, pick)
    cell_idx = picks[0]
    ch_names = None
    unit = None
    metadata = spk.metadata

    if isinstance(arr, xr.DataArray):
        if time is None:
            if 'time' not in arr.coords:
                raise ValueError('When ``time=None`` the ``arr`` xarray has '
                                 'to contain a coordinate named "time". '
                                 'Alternatively, pass the name of the time '
                                 'coordinate in ``time`` input argument.')
            time = arr.coords['time'].values
        else:
            if isinstance(time, str):
                if time not in arr.coords:
                    raise ValueError(f'Coordinate named "{time}" not found in '
                                     '``arr`` xarray.')
                time = arr.coords[time].values
            else:
                raise ValueError('When ``arr`` is an xarray ``time`` input '
                                 'argument has to be either ``None`` or a '
                                 f'string, got {type(time)}.')

    elif isinstance(arr, np.ndarray):
        if time is None:
            raise ValueError('When ``arr`` is an ndarray, ``time`` input '
                             'argument has to be an array of time points '
                             'for each sample of the time dimension.')
    else:
        import mne
        if isinstance(arr, mne.Epochs):
            time = arr.times
            ch_names = arr.ch_names
            sfreq = arr.info['sfreq']
            unit = 'V'
            if metadata is None:
                metadata = arr.metadata

            # VERSION: copy argument introduced in mne 1.6
            try:
                arr = arr.get_data(copy=False)
            except TypeError:
                arr = arr.get_data()
        else:
            raise ValueError('``arr`` has to be either an xarray, numpy array '
                             f'or mne.Epochs, got {type(arr)}.')

    if sfreq is None:
        sfreq = 1 / np.diff(time).mean()
    if ch_names is None:
        n_channels = arr.shape[1]
        ch_names = np.arange(n_channels)

    spike_centered = list()
    window_samples, half_win = _symmetric_window_samples(winlen, sfreq)
    window_time = window_samples / sfreq
    winlims = np.array([-half_win, half_win + 1])[None, :]
    lims = [0, len(time)]
    tri_is_ok = np.zeros(len(spk.trial[cell_idx]), dtype='bool')
    all_windows = list()

    boundaries, trials = _get_trial_boundaries(spk, picks[0])
    for idx, tri_idx in enumerate(trials):
        sel = slice(boundaries[idx], boundaries[idx + 1])
        tms = spk.time[cell_idx][sel]

        closest_smp = find_index(time, tms)
        twins = closest_smp[:, None] + winlims
        good = ((twins >= lims[0]) & (twins <= lims[1])).all(axis=1)
        all_windows.append(twins[good])
        tri_is_ok[sel] = good

    window_idx = 0
    n_epochs = tri_is_ok.sum()
    spike_centered = np.zeros((n_epochs, len(ch_names), len(window_time)))
    for tri_idx, twins in zip(trials, all_windows):
        for twin in twins:
            sig_part = arr[tri_idx, :, twin[0]:twin[1]]
            spike_centered[window_idx] = sig_part
            window_idx += 1

    # prepare coordinates
    spike_idx = np.where(tri_is_ok)[0]
    tri = spk.trial[cell_idx][tri_is_ok]

    coords = {'spike': spike_idx, 'channel': ch_names,
              'time': window_time, 'trial': ('spike', tri)}
    coords = _inherit_metadata(coords, metadata, 'spike', tri=tri)

    # construct xarray and assign coords
    spike_centered = xr.DataArray(
        spike_centered, dims=['spike', 'channel', 'time'],
        coords=coords, name='amplitude')
    if unit is not None:
        spike_centered.attrs['unit'] = unit

    return spike_centered


# TODO: differentiate between shuffling spike-trials vs just metadata
#       -> an argument for that?
#       -> or just name this shuffle_spikes
def shuffle_trials(spk, drop_timestamps=True, drop_waveforms=True):
    '''Create a copy of the SpikeEpochs object with shuffled trials.

    Here the spike-trial relationship is shuffled, not trial metadata.
    Shuffling spikes is more costly than simply shuffling metadata, but it is
    necessary when the spike-trial relationship is important (for example in
    spike-triggered averaging).

    Parameters
    ----------
    spk : SpikeEpochs
        SpikeEpochs object.
    drop_timestamps : bool
        If True, timestamps are not copied to the new object.
    drop_waveforms : bool
        If True, waveforms are not copied to the new object.

    Returns
    -------
    new_spk : SpikeEpochs
        SpikeEpochs object with shuffled trials.
    '''
    new_spk = spk.copy()

    n_tri = spk.n_trials
    n_cells = spk.n_units()
    tri_idx = np.arange(n_tri)
    np.random.shuffle(tri_idx)

    has_timestamps = spk.timestamps is not None
    has_waveforms = spk.waveform is not None

    if drop_timestamps:
        new_spk.timestamps = None
        has_timestamps = False
    if drop_waveforms:
        new_spk.waveform = None
        has_waveforms = False

    for cell_idx in range(n_cells):
        tri_limits, tri_id = _get_trial_boundaries(spk, cell_idx)
        n_spikes = np.diff(tri_limits)

        start_idx = 0
        for ix, tri in enumerate(tri_idx):
            pos = np.where(tri_id == tri)[0]
            if len(pos) > 0:
                pos = pos[0]
                limits = tri_limits[pos:pos + 2]
                n_spk = n_spikes[pos]

                slc = slice(start_idx, start_idx + n_spk)
                new_spk.trial[cell_idx][slc] = ix
                new_spk.time[cell_idx][slc] = (
                    spk.time[cell_idx][limits[0]:limits[1]]
                )

                if has_timestamps:
                    new_spk.timestamps[cell_idx][slc] = (
                        spk.timestamps[cell_idx][limits[0]:limits[1]]
                    )

                if has_waveforms:
                    new_spk.waveform[cell_idx][slc] = (
                        spk.waveform[cell_idx][limits[0]:limits[1]]
                    )

                start_idx += n_spk
    return new_spk


# TODO: change name to something more descriptive like "select_data"?
# CONSIDER: change the loop to use .groupby() xarr method instead of _get_arr
#           (might be faster)
def extract_data(xarr_dict, df, sub_col='sub', ses_col=None, ses_coord='sub',
                 df2xarr=None):
    '''Extract data from xarray dictionary using a dataframe.

    Parameters
    ----------
    xarr_dict : dict | xarray.DataArray
        Dictionary with xarrays or one xarray.DataArray.
    df : pandas.DataFrame
        DataFrame with selection properties.
    sub_col : str
        Name of the column in the DataFrame that contains subject / session
        information.
    ses_col : str | None
        Name of the column in the DataFrame that contains session information.
    ses_coord : str
        Name of the subject / session coordinate in the xarray. Defaults to
        ``'sub'``.
    df2xarr : dict | None
        Dictionary that maps DataFrame columns to xarray coordinates. If None,
        the default is ``{'label': 'region'}``.

    Returns
    -------
    xarr_out : dict of xarray.DataArray | xarray.DataArray
        Dictionary with selected xarray cells.
    row_indices : np.ndarray
        Array with indices of rows.
    '''
    import xarray as xr
    assert isinstance(xarr_dict, (dict, xr.DataArray))
    has_dict = isinstance(xarr_dict, dict)

    if df2xarr is None:
        df2xarr = {'label': 'region'}

    if has_dict:
        keys = list(xarr_dict.keys())
        xarr_out = dict()
    else:
        import pandas as pd
        keys = pd.unique(xarr_dict.coords[ses_coord].values)
        xarr_out = list()

    # TODO - check for sub / ses consistency and raise / warn
    #        instead of doing too much magic
    remove_sub_prefix = 'sub-' in df[sub_col].values[0]
    if ses_col is not None:
        remove_ses_prefix = 'ses-' in df[ses_col].values[0]
    else:
        remove_ses_prefix = False

    # TODO - check for sub / ses consistency and raise / warn
    #        instead of doing too much magic
    if remove_sub_prefix or remove_ses_prefix:
        df = df.copy()
        if remove_sub_prefix:
            df[sub_col] = df[sub_col].str.replace('sub-', '')
        if remove_ses_prefix:
            df[ses_col] = df[ses_col].str.replace('ses-', '')

    row_indices = list()
    for key in keys:
        sub, ses = parse_sub_ses(key, remove_sub_prefix=remove_sub_prefix,
                                 remove_ses_prefix=remove_ses_prefix)
        df_sel = df.query(f'{sub_col} == "{sub}"')
        if ses is not None and ses_col is not None:
            df_sel = df_sel.query(f'{ses_col} == "{ses}"')

        xarr = _get_arr(xarr_dict, key, ses_coord=ses_coord)

        n_cells = xarr.sizes['cell']
        mask_all = np.zeros(n_cells, dtype=bool)
        row_per_unit = np.zeros(n_cells, dtype=int)

        for row_idx in df_sel.index:
            mask_this = np.ones(n_cells, dtype=bool)
            for df_col, xarr_col in df2xarr.items():
                mask = (xarr.coords[xarr_col].values
                        == df_sel.loc[row_idx, df_col])
                mask_this &= mask

            row_per_unit[mask_this] = row_idx
            mask_all |= mask_this

        xarr_sel = xarr.sel(cell=mask_all)
        row_per_unit = row_per_unit[mask_all]

        row_indices.append(row_per_unit)
        if has_dict:
            xarr_out[key] = xarr_sel
        else:
            xarr_out.append(xarr_sel)

    row_indices = np.concatenate(row_indices)
    if not has_dict:
        xarr_out = xr.concat(xarr_out, dim='cell')

    return xarr_out, row_indices


def _get_arr(arr, sub_ses, ses_coord='sub'):
    import xarray as xr
    if isinstance(arr, dict):
        arr = arr[sub_ses]
    elif isinstance(arr, xr.DataArray):
        arr = arr.query({'cell': f'{ses_coord} == "{sub_ses}"'})
    return arr


# TODO:
# - [ ] better argument names:
#     -> is per_cell_query (per_cell_select etc.) even needed is we
#        have per_cell=True and pass to specific subfunction?
#        (I don't know what I meant by "pass to psecific subfunction"..)
# - [ ] select vs per_cell_query behavior -> first one is done after zscoring
#       the second one before
def aggregate(frate, groupby=None, select=None, per_cell_query=None,
              zscore=False, baseline=False, per_cell=False,
              backend='xarray'):
    """
    Prepare spikes object for firing rate analysis.

    Parameters
    ----------
    frate : xarray.DataArray | dict
        Firing rate data. Output of ``.spike_rate()`` or ``.spike_density()``
        methods.
    groupby : str | False
        Condition by which trials are grouped and averaged.
    select : str | None
        A query to perform on the SpikeEpochs object to select trials
        fulfilling the query. For example ``'ifcorrect == True'`` will select
        those trials where ifcorrect column (whether response was correct) is
        True.
    per_cell_query : dict | None
        An xarray-compatible query to perform on the SpikeEpochs object
        separately for each cell. These are often properties related to cell
        selectivity, like whether the preferred stimulus is in memory etc.
    zscore : bool | tuple | xarray.DataArray
        Whether (and how) to zscore firing rate of each cell.  Defaults to
        ``False``, which does not zscore cell firing rate time courses.
        If True, the whole array is used to calculate mean and standard
        deviation for zscoring. If tuple, it is interpreted as time range to
        use to calculate mean and standard deviation. If xarray.DataArray,
        this xarray is used to calculate mean and standard deviation.
    baseline : tuple | False
        If not ``False`` (default) - ``(tmin, tmax)`` tuple specifying time
        limits for baseline calculation. Baseline correction is performed
        after zscoring.
    per_cell : bool
        Whether to perform selection and groupby operations on each cell
        separately. This is much slower, but necessary when the selection is
        cell-specific, e.g. when selecting only cells that are
        stimulus-selective (then the preferred stimulus is cell-specific).
    backend : {'xarray', 'numba'}
        Backend used for ``per_cell=True`` aggregation. ``'xarray'`` uses the
        existing cell-by-cell xarray implementation. ``'numba'`` uses a
        faster grouped reduction via ``numbagg``. Defaults to ``'xarray'``.

    Returns
    -------
    frates : xarray.DataArray
        Aggregated firing rate data.
    """
    import xarray as xr

    input_dct = isinstance(frate, dict)
    input_xr = isinstance(frate, xr.DataArray)
    _aggregate_safety_checks(input_dct, input_xr, backend)
    groupby = _prepare_groupby(groupby)

    if input_dct:
        return _aggregate_dict(
            frate, groupby=groupby, select=select,
            per_cell_query=per_cell_query, zscore=zscore, baseline=baseline,
            per_cell=per_cell, backend=backend
        )

    if per_cell_query is not None:
        per_cell = True

    _validate_xarray_for_aggregation(frate, groupby, per_cell)

    if not per_cell:
        return _aggregate_xarray(frate, groupby, zscore, select, baseline)

    if backend == 'xarray':
        return _aggregate_per_cell_xarray(
            frate, groupby, zscore, select, baseline,
            per_cell_query=per_cell_query
        )

    _aggregate_safety_checks_numba(per_cell_query)
    return _aggregate_per_cell_numba(
        frate, groupby, zscore, select, baseline
    )


def _aggregate_safety_checks(input_dct, input_xr, backend):
    if backend not in ('xarray', 'numba'):
        raise ValueError('Backend can be only "xarray" or "numba".')

    if (not input_dct) and (not input_xr):
        raise TypeError('frate has to be an xarray.DataArray or dictionary of '
                        'xarray.DataArrays.')


def _aggregate_safety_checks_numba(per_cell_query):
    if per_cell_query is not None:
        raise NotImplementedError(
            '`per_cell_query` is not implemented for backend="numba".'
        )

    if not has_numbagg():
        raise ImportError(
            'numbagg package is required for the "numba" backend.'
        )


# TODO - just assume somewhere upstream that the first dim is "cell-like"
def _aggregate_per_cell_xarray(frate, groupby, zscore, select, baseline,
                               per_cell_query=None):
    import xarray as xr

    frates = list()
    n_cells = frate.sizes['cell']
    zscore_is_xarray = isinstance(zscore, xr.DataArray)
    for cell_idx in range(n_cells):
        frate_cell = frate[cell_idx]

        if zscore_is_xarray:
            zscore_cell = zscore[cell_idx]
        else:
            zscore_cell = zscore

        if per_cell_query is not None:
            frate_cell = _ensure_queryable_xarray(frate_cell)
            frate_cell = frate_cell.query(per_cell_query)
            # should zscore_cell be queried as well?

        frate_cell = _aggregate_xarray(
            frate_cell, groupby, zscore_cell, select, baseline
        )
        frates.append(frate_cell)

    if len(frates) > 0:
        frates = xr.concat(frates, dim='cell')
        return _reorder_dims(frates, groupby)
    else:
        return None


def _aggregate_zscore_select_xarray(frate, zscore, select):
    is_zscore_bool = isinstance(zscore, bool)
    if not is_zscore_bool or zscore:
        bsln = None if is_zscore_bool else zscore
        frate = zscore_xarray(frate, baseline=bsln)

    if select is not None:
        frate = _ensure_queryable_xarray(frate)
        frate = frate.query(trial=select)

    return frate


def _aggregate_apply_baseline(frate, baseline):
    if baseline:
        time_range = slice(baseline[0], baseline[1])
        bsln = frate.sel(time=time_range).mean(dim='time')
        frate -= bsln

    return frate


def _reorder_dims(arr, groupby):
    '''Make sure the order is cells, groupby dims, rest (time).'''
    first_dims = ['cell'] + [dim for dim in groupby if dim in arr.dims]
    last_dims = [dim for dim in arr.dims if dim not in first_dims]
    arr = arr.transpose(*(first_dims + last_dims))
    return arr


# TODO: could be moved to utils
def _prepare_groupby(groupby):
    groupby = list() if not groupby else (
        [groupby] if isinstance(groupby, str) else groupby)
    return groupby


# TODO: merge common parts with xarray function? Will hold on with this for
#       now, as some parts may be moved over to numba
# CONSIDER: move to numba?
def _aggregate_per_cell_numba(frate, groupby, zscore, select, baseline):
    '''Numba-accelerated per-cell aggregation.'''
    import xarray as xr
    from numbagg import group_nanmean

    # TODO: some of this could be later moved to numba
    frate = _aggregate_zscore_select_xarray(frate, zscore, select)

    if not groupby:
        frate = frate.mean(dim='trial')
        return _aggregate_apply_baseline(frate, baseline)

    levels, labels = _construct_per_cell_group_labels(frate, groupby)
    n_levels = [len(lev) for lev in levels]
    n_groups = np.prod(n_levels)

    values = frate.values
    # TODO: this could be moved to numba to further speed up
    if labels.ndim == 1:
        grouped = group_nanmean(
            values, labels, axis=1, num_labels=n_groups
        )
    else:
        grouped = np.stack([
            group_nanmean(
                values[cell_idx], labels[cell_idx],
                axis=0, num_labels=n_groups
            )
            for cell_idx in range(frate.sizes['cell'])
        ], axis=0)

    # TODO: similar code is used in other places to "cloth up"
    #       numpy arrays to xarray (for example selectivity or when
    #       constructing borsar.Clusters)
    # move the aggregated dim as second (just after cells) and reshape
    grouped = np.moveaxis(grouped, -1, 1)
    new_shape = (frate.sizes['cell'],) + tuple(n_levels)

    coords = {'cell': frate.coords['cell'].values}
    data_dims = [dim for dim in frate.dims if dim not in ('cell', 'trial')]
    for dim in data_dims:
        new_shape += (frate.sizes[dim],)
        coords[dim] = frate.coords[dim].values
    grouped = grouped.reshape(new_shape)

    dims = ['cell'] + groupby + data_dims
    for grp, lev in zip(groupby, levels):
        coords[grp] = lev

    # TODO: this could be done in an inherit function
    for coord_name in find_nested_dims(frate, 'cell'):
        coords[coord_name] = ('cell', frate.coords[coord_name].values)

    frate = xr.DataArray(
        grouped, dims=dims, coords=coords, name=frate.name,
        attrs=frate.attrs
    )
    frate = _aggregate_apply_baseline(frate, baseline)
    return frate


def _construct_per_cell_group_labels(frate, groupby):
    levels = list()
    label_arrays = list()

    n_cells = frate.sizes['cell']
    n_trials = frate.sizes['trial']

    for coord_name in groupby:
        coord = frate.coords[coord_name]
        # TODO: here we test which coords are multi-dim, might be useful later
        if coord.ndim == 2 and not (coord.dims == ('cell', 'trial')):
            coord = coord.transpose('cell', 'trial')
        coord_vals = coord.values
        coord_levels = np.unique(coord_vals)
        levels.append(coord_levels)

        mapping = {value: idx for idx, value in enumerate(coord_levels)}
        if coord.ndim == 1:
            labels = np.array([mapping[val] for val in coord_vals], dtype=int)
        else:
            labels = np.array(
                [mapping[val] for val in coord_vals.ravel()], dtype=int
            ).reshape(coord_vals.shape)
        label_arrays.append(labels)

    if len(label_arrays) == 1:
        labels = label_arrays[0]
    else:
        # TODO: here we test which coords are multi-dim, might be useful later
        #       the single-dim coords are broadcast
        has_per_cell_labels = any(labels.ndim == 2 for labels in label_arrays)
        if has_per_cell_labels:
            label_arrays = [
                np.broadcast_to(labels[None, :], (n_cells, n_trials))
                if labels.ndim == 1 else labels
                for labels in label_arrays
            ]
        labels = np.ravel_multi_index(
            tuple(label_arrays), dims=tuple(len(lev) for lev in levels)
        )

    return levels, labels


def _aggregate_xarray(frate, groupby, zscore, select, baseline):
    """Aggregate xarray.DataArray with firing rate data.

    The aggregation is performed within cells, i.e. the firing rate of each
    cell is averaged across trials. Optionally, the data can be z-scored
    (separately for each cell) and baseline corrected.

    Parameters
    ----------
    frate : xarray.DataArray
        Firing rate data.
    groupby : str | list | None
        Dimension to groupby and average along.
    zscore : bool | tuple | xarray.DataArray
        Whether (and how) to zscore firing rate of each cell.  Defaults to
        ``False``, which does not zscore cell firing rate time courses.
        If True, the whole array is used to calculate mean and standard
        deviation for zscoring. If tuple, it is interpreted as time range to
        use to calculate mean and standard deviation. If xarray.DataArray,
        this xarray is used to calculate mean and standard deviation.
    select : str | None
        A query to perform on the DataArray to select trials fulfilling the
        query. For example ``'ifcorrect == True'`` will select those trials
        where ifcorrect trial coord (whether response was correct) is True.
    baseline : tuple | False
        If not ``False`` - ``(tmin, tmax)`` tuple specifying time limits of
        baseline correction. The baseline correction is performed after
        zscoring.

    Returns
    -------
    frate : xarray.DataArray
        Aggregated firing rate data.
    """
    frate = _aggregate_zscore_select_xarray(frate, zscore, select)
    frate = nested_groupby_apply(frate, groupby)
    frate = _aggregate_apply_baseline(frate, baseline)
    return frate


# CONSIDER: use flox instead?
def nested_groupby_apply(array, groupby, apply_fn=None):
    """Apply function to nested groupby.

    A hack from xarray github, posted by user https://github.com/hottwaj:
    https://github.com/pydata/xarray/issues/324#issuecomment-265462343

    Parameters
    ----------
    array : xarray.DataArray
        DataArray to groupby and apply function to.
    groupby : str | list | None
        Dimensions/variables to apply groupby operation to. Can be:
        * str: single variable is used to group by.
        * list: multiple variables are used to group by.
        * None: no groupby operation is performed.
    apply_fn : function
        Function to apply to grouped DataArray. If ``None``, the mean along
        'trial' dimension is used.

    Returns
    -------
    array : xarray.DataArray
        DataArray after groupby operations.
    """

    if apply_fn is None:
        # average over trial by default
        def apply_fn(arr): return arr.mean(dim='trial')

    if isinstance(groupby, str):
        groupby = [groupby]

    if groupby is None or len(groupby) == 0:
        return apply_fn(array)

    if len(groupby) == 1:
        return array.groupby(groupby[0]).map(apply_fn, shortcut=False)
    else:
        return array.groupby(groupby[0]).map(
            nested_groupby_apply, groupby=groupby[1:], apply_fn=apply_fn,
            shortcut=False)


# TODO: this could be changed and used with apply_dict / dict_apply
#       the dict apply function could have output='xarray' option
# - [ ] we need a separate function that checks whehter input is dict of
#       xr.DataArray objects
def _aggregate_dict(frates, groupby=None, select=None,
                    per_cell_query=None, zscore=False, baseline=False,
                    per_cell=False, backend='xarray'):
    import xarray as xr

    keys = list(frates.keys())

    # zscore can't be an array, must be a dict of arrays, with matching keys
    msg = ('When aggregating a dictionary of DataArrays, the '
           '`zscore` can\'t be a DataArray, but a matching '
           'dictionary of DataArrays.')
    zscore_dict = isinstance(zscore, dict)

    if zscore_dict:
        zscore_keys = zscore.keys()
        missing_keys = [key for key in keys if key not in zscore_keys]
        if len(missing_keys):
            use_msg = msg + (' Following keys are present in `frates` '
                             'dictionary, but absent in `zscore`: '
                             + str(missing_keys))
            raise TypeError(use_msg)
    elif isinstance(zscore, xr.DataArray):
        raise TypeError(msg)

    aggregated = list()

    for key in keys:
        frate = frates[key]
        zscr = zscore[key] if zscore_dict else zscore
        frate_agg = aggregate(
            frate, groupby=groupby, select=select,
            per_cell_query=per_cell_query, zscore=zscr, baseline=baseline,
            per_cell=per_cell, backend=backend
        )
        if frate_agg is not None:
            aggregated.append(frate_agg)
            # TODO: assign subject / session information coordinate
            #       - only if not already present ?

    aggregated = xr.concat(aggregated, dim='cell')
    return aggregated


def zscore_xarray(arr, groupby='cell', baseline=None):
    '''
    Z-score an xarray.DataArray.

    If the array contains `groupby` dimension (by default 'cell'), z-score
    each element of this dimension (each cell) separately.

    Parameters
    ----------
    arr : xarray.DataArray
        Data to z-score.
    groupby : str
        Dimension name to z-score separately.
    baseline : None | tuple | xarray.DataArray
        If None, the whole array is used to calculate mean and standard
        deviation. If tuple, the time range is used to calculate mean and
        standard deviation. If xarray.DataArray, this xarray is used to
        calculate mean and standard deviation.

    Returns
    -------
    arr : xarray.DataArray
        Z-scored data.
    '''
    import xarray as xr

    if baseline is None:
        baseline_arr = arr
    elif isinstance(baseline, tuple):
        assert len(baseline) == 2
        time_range = slice(*baseline)
        baseline_arr = arr.sel(time=time_range)
    elif isinstance(baseline, xr.DataArray):
        baseline_arr = baseline
    else:
        raise ValueError('baseline has to be None, tuple or xarray.DataArray.')

    has_cell_dim = (groupby in baseline_arr.dims
                    and len(baseline_arr.coords[groupby]) > 1)

    if not has_cell_dim:
        avg, std = baseline_arr.mean(), baseline_arr.std()
    else:
        dims = tuple(dim for dim in baseline_arr.dims if dim != groupby)
        avg, std = baseline_arr.mean(dim=dims), baseline_arr.std(dim=dims)

    arr = (arr - avg) / std
    return arr


def dict_to_xarray(data, dim_name='cell', select=None, ses_coord='sub',
                   ses_name=None):
    '''Convert dictionary to xarray.DataArray.

    Parameters
    ----------
    data : dict
        Dictionary with xarray data to concatenate. Keys are subject / session
        names and values are xarrays.
    dim_name : str
        Name of the dimension to concatenate along. Defaults to ``'cell'``.
        This dimension is also enriched with subject / session information from
        the dictionary keys.
    select : dict | None
        Trial selection query. If not None, select is passed to .query() method
        of the xarray. This can be useful to select only specific data from the
        xarray, which can be difficult to do after concatenation (after
        concatenation some coordinates may become multi-dimensional and
        querying would raise an error "Unlabeled multi-dimensional array cannot
        be used for indexing").
    ses_coord : str
        Name of the subject / session coordinate that will be automatically
        added to the concatenated dimension from the dictionary keys. Defaults
        to ``'sub'``.

    Returns
    -------
    arr : xarray.DataArray
        DataArray with data from the dictionary.
    '''
    import xarray as xr

    assert isinstance(data, dict)
    _check_ses_coord(None, ses_coord, ses_name)

    keys = list(data.keys())
    all_xarr = [isinstance(data[sb], (xr.DataArray, xr.Dataset))
                for sb in keys]
    assert all(all_xarr)

    if (select is not None) and (not isinstance(select, dict)):
        select = {'trial': select}

    arr_list = list()
    all_coord_dims = {}  # coord_name -> dims
    coord_dtypes = {}    # coord_name -> preferred dtype

    for key, arr in data.items():
        if select is not None:
            if select is not None and arr.name is None:
                arr.name = 'data'

            arr = arr.query(select)

            # if trial was in select dict, then we should reset trial indices
            if 'trial' in select and 'trial' in list(arr.coords):
                arr = arr.reset_index('trial', drop=True)

        # add subject / session information to the concatenated dimension
        arr = assign_session_coord(
            arr, key, dim_name=dim_name, ses_coord=ses_coord)

        for coord_name, coord in arr.coords.items():
            if coord_name not in all_coord_dims:
                all_coord_dims[coord_name] = coord.dims
                coord_dtypes[coord_name] = coord.dtype

        arr_list.append(arr)

    # Fill in missing coordinates with appropriate dummies
    for arr in arr_list:
        for coord_name, dims in all_coord_dims.items():
            if coord_name not in arr.coords:
                shape = tuple(arr.sizes[d] for d in dims)
                dtype = coord_dtypes[coord_name]
                missing = _get_missing_value(dtype)
                filler = np.full(shape, missing, dtype=dtype)
                arr.coords[coord_name] = (dims, filler)

    arr = xr.concat(
        arr_list, dim=dim_name, coords='different', compat='equals',
        combine_attrs='override')
    return arr


def apply_dict(data, fun=None, select=None, inplace=False, reset_index=True,
               return_type='dict', ses_coord='sub'):
    """Apply a function to each item in a key -> xarray dictionary.

    This helper is intended for the common ``session -> xarray`` dictionary
    structure used across ``pylabianca``. It can be used to filter the xarrays
    before applying a function, and optionally concatenate the results into a
    single xarray.

    Parameters
    ----------
    data : dict of xarray.DataArray | dict of xarray.Dataset
        Dictionary where keys are subject / session names and values are
        xarray objects.
    fun : callable | None
        Function applied to each selected xarray. The function must accept a
        single xarray argument. If ``None``, only selection is applied.
        Additional arguments can be supplied with :func:`functools.partial`.
    select : str | dict | None
        Optional selection. If ``select`` is not None and not a
        dictionary, it is interpreted as a query for the ``'trial'``
        dimension.
    inplace : bool
        If ``True``, modify the input dictionary in place. If ``False``, a new
        dictionary is returned. Defaults to ``False``.
    reset_index : bool
        Whether to reset the ``'trial'`` index after trial selection. This is
        only used when the effective selection contains the ``'trial'`` key.
        Defaults to ``True``.
    return_type : {'dict', 'xarray'}
        Output type to return. If ``'dict'``, return a dictionary with
        per-session results. If ``'xarray'``, concatenate the results with
        :func:`pylabianca.analysis.dict_to_xarray`. Defaults to ``'dict'``.
    ses_coord : str
        Name of the session coordinate to add when ``return_type='xarray'``.
        Defaults to ``'sub'``.

    Returns
    -------
    out : dict | xarray.DataArray | xarray.Dataset
        Processed dictionary or concatenated xarray, depending on
        ``return_type``.
    """
    import xarray as xr

    if not isinstance(data, dict):
        raise TypeError(f'`data` must be a dictionary. Got {type(data)}.')

    if return_type not in ('dict', 'xarray'):
        raise ValueError(
            '`return_type` must be either "dict" or "xarray". '
            f'Got {return_type}.'
        )

    all_xarr = [isinstance(val, (xr.DataArray, xr.Dataset))
                for val in data.values()]
    if not all(all_xarr):
        bad_type = type(next(val for val in data.values()
                             if not isinstance(val, (xr.DataArray,
                                                     xr.Dataset))))
        raise TypeError(
            'All values in `data` must be xarray.DataArray or xarray.Dataset. '
            f'Found {bad_type}.'
        )

    if select is not None and not isinstance(select, dict):
        select = {'trial': select}

    out = data if inplace else dict()

    for key, arr in data.items():
        this_arr = arr

        if select is not None:
            this_arr = _ensure_queryable_xarray(this_arr)
            this_arr = this_arr.query(select)

            trial_has_coord = 'trial' in this_arr.coords
            if reset_index and 'trial' in select and trial_has_coord:
                this_arr = this_arr.reset_index('trial', drop=True)

        if fun is not None:
            this_arr = fun(this_arr)

        out[key] = this_arr

    if return_type == 'xarray':
        out = dict_to_xarray(out, ses_coord=ses_coord)

    return out


def _get_missing_value(dtype):
    """Return a reasonable missing value for the given dtype."""
    if np.issubdtype(dtype, np.floating):
        return np.nan
    elif np.issubdtype(dtype, np.integer):
        return -1
    elif np.issubdtype(dtype, np.str_):
        return ""  # "missing" can end up trimmed to "m"
    else:
        return None


def _check_ses_coord(arr, ses_coord, ses_name):
    if ses_name is not None:
        warning.warn("`ses_name` has been renamed to `ses_coord`",
                     FutureWarning)

    if arr is not None:
        if ses_coord not in arr.coords:
            raise ValueError('provided `ses_coord` is not present in DataArray'
                            ' coordinates.')


def xarray_to_dict(xarr, ses_coord='sub', reduce_coords=True,
                   ensure_correct_reduction=True, ses_name=None):
    '''Convert multi-session xarray to dictionary of session -> xarray pairs.

    Note, that it is assumed that each session is a contiguous block in the
    xarray along the dimension of the session coordinate.

    Parameters
    ----------
    xarr : xarray.DataArray
        Multi-session DataArray.
    ses_coord : str
        Name of the session coordinate. Defaults to ``'sub'``.
    reduce_coords : bool
        If True, reduce coordinates were turned to cell x trial coordinates
        when concatenating different session xarrays. This happens when
        the order of the trial metadata (additional trial coordinates like
        condition or response correctness) is different across concatenated
        sessions. To keep these original trial metadata they have to be turned
        to cell x trial format. When splitting back to dictionary of session
        xarrays, this reduction can be undone. Defaults to True.
    ensure_correct_reduction : bool
        If True, ensure that the coord reduction is correct: check that,
        indeed, all within-session trial metadata that is cell x trial is
        the same across cells. See ``reduce_coords`` argument for more
        information. Defaults to True, but can be slow, so set to False if
        you are sure that all within-session trial metadata can be reduced
        from ``cell x trial`` to just trial.

    Returns
    -------
    xarr_dct : dict
        Dictionary with session names as keys and xarrays as values.
    '''
    import xarray as xr
    xarr_dct = dict()

    if not isinstance(xarr, (xr.DataArray, xr.Dataset)):
        raise TypeError('`xarr` has to be either xarray.DataArray or '
                        'xarray.Dataset.')

    _check_ses_coord(xarr, ses_coord, ses_name)
    sessions_all = xarr.coords[ses_coord]
    assert len(sessions_all.dims) == 1
    obs_dim = sessions_all.dims[0]
    sessions, ses_idx = np.unique(sessions_all.values, return_index=True)

    sort_idx = np.argsort(ses_idx)
    sessions = sessions[sort_idx]
    ses_idx = ses_idx[sort_idx]
    ses_idx = np.append(ses_idx, xarr.coords[obs_dim].shape[0])

    for idx, ses in enumerate(sessions):
        arr = xarr.isel({obs_dim: slice(ses_idx[idx], ses_idx[idx + 1])})
        if reduce_coords:
            new_coords = dict()
            drop_coords = list()
            if 'trial' in arr.coords:
                nested_coords = find_nested_dims(arr, (obs_dim, 'trial'))
            else:
                nested_coords = list()

            for coord in nested_coords:
                these_coords = arr.coords[coord].values
                one_cell = these_coords[[0]]
                if ensure_correct_reduction:
                    cmp = one_cell == these_coords
                    if cmp.all():
                        drop_coords.append(coord)
                        new_coords[coord] = ('trial', one_cell[0])
                else:
                    drop_coords.append(coord)
                    new_coords[coord] = ('trial', one_cell[0])

            if len(drop_coords) > 0:
                arr = arr.drop_vars(drop_coords)
                arr = arr.assign_coords(new_coords)

        xarr_dct[ses] = arr

    return xarr_dct
