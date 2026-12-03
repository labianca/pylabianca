"""Readers for NWB 2.x HDF5 files."""
import h5py
import numpy as np
import pandas as pd

from .spikes import Spikes


def _open_nwb(fname):
    try:
        from pynwb import NWBHDF5IO
    except ImportError as exc:
        raise ImportError("Reading NWB files requires the optional 'pynwb' "
                          "package. Install pylabianca[nwb].") from exc
    return NWBHDF5IO(str(fname), mode='r', load_namespaces=True)


def _scalar_metadata(table):
    """Read scalar numeric and text columns without loading ragged arrays."""
    from hdmf.common import DynamicTableRegion, VectorIndex

    columns = {}
    for name in table.colnames:
        column = table[name]
        if isinstance(column, (VectorIndex, DynamicTableRegion)):
            continue
        data = column.data
        dtype = np.dtype(data.dtype)
        if len(data.shape) == 1 and (dtype.kind in 'biufSU'
                                     or h5py.check_string_dtype(dtype)):
            columns[name] = column[:]
    return pd.DataFrame(columns, index=table.id[:])


def _unit_metadata(units):
    from hdmf.common import VectorIndex

    cells = _scalar_metadata(units).rename_axis('id').reset_index()
    if 'electrodes' not in units.colnames or not len(units):
        return cells

    ref = units['electrodes']
    if isinstance(ref, VectorIndex):
        positions = np.split(ref.target.data[:], ref.data[:-1].astype(np.intp))
        electrode_table = ref.target.table
    else:
        positions = ref.data[:].reshape(-1, 1)
        electrode_table = ref.table

    electrodes = _scalar_metadata(electrode_table)
    records = []
    for rows in positions:
        if len(rows) == 1:
            row = rows[0]
            record = electrodes.iloc[row].to_dict()
            record['electrode_id'] = electrodes.index[row]
        else:
            record = {'electrode_id': tuple(electrodes.index[rows])}
        records.append(record)
    return cells.join(pd.DataFrame(records), rsuffix='_electrode')


def _read_waveforms(fname, timestamps):
    """Read one waveform per spike from a doubly indexed NWB column."""
    with h5py.File(fname, 'r') as file:
        units = file['units']
        if 'waveforms' not in units:
            return None, None, None
        # Some MatNWB files omit waveforms from colnames, so PyNWB cannot
        # expose them through the Units object. The stored indices still
        # identify the waveforms unambiguously.
        data = units['waveforms']
        inner = units['waveforms_index'][:]
        outer = units['waveforms_index_index'][:]
        ends = np.cumsum([len(times) for times in timestamps], dtype=np.intp)
        n_spikes = sum(map(len, timestamps))
        # Standard NWB indexes electrodes within spikes and spikes within units.
        # The Sternberg release indexes spikes within electrodes, one per unit.
        standard = (np.array_equal(outer, ends)
                    and np.array_equal(inner, np.arange(1, n_spikes + 1)))
        single_wire = (np.array_equal(inner, ends)
                       and np.array_equal(outer, np.arange(1, len(ends) + 1)))
        if (data.ndim != 2 or len(data) != n_spikes
                or not (standard or single_wire)):
            raise ValueError('Expected one single-electrode waveform per spike.')
        if not len(ends):
            return None, None, None
        waves = np.split(data[:], ends[:-1])
        rate = data.attrs.get('sampling_rate')
        wave_time = None
        if rate is not None:
            wave_time = np.arange(data.shape[1]) * (1000. / rate)
            wave_time -= data.attrs.get('time_before_peak_in_ms', 0.)
        unit = data.attrs.get('unit', 'volts')
    return waves, wave_time, unit


def read_nwb(fname, waveform=False):
    """Read sorted units from an NWB file as continuous spikes.

    Parameters
    ----------
    fname : path-like
        NWB 2.x HDF5 file with a top-level Units table.
    waveform : bool
        Read individual single-electrode waveforms. By default the waveform
        arrays are skipped.

    Returns
    -------
    spk : Spikes
        Spike timestamps in seconds on the NWB session clock (sfreq=1).
        Cell information includes NWB unit IDs, scalar unit columns and
        electrode metadata for units associated with one electrode. Waveform
        amplitudes retain their stored unit, recorded in cellinfo.waveform_unit.
    """
    with _open_nwb(fname) as io:
        units = io.read().units
        if units is None or 'spike_times' not in units.colnames:
            raise ValueError('The NWB file has no Units table with spike_times.')
        timestamps = [units.get_unit_spike_times(i) for i in range(len(units))]
        cells = _unit_metadata(units)
    # Keep the native labels and also expose the channel/cluster names used
    # by pylabianca when sorting OSort units in the Sternberg release.
    for native, name in [('origChannel', 'channel'), ('clusterID_orig', 'cluster')]:
        if native in cells and name not in cells:
            cells[name] = cells[native]
    waves = wave_time = None
    if waveform:
        waves, wave_time, unit = _read_waveforms(fname, timestamps)
        if waves is not None:
            cells['waveform_unit'] = unit
    names = [f'unit{unit_id}' for unit_id in cells['id']]
    return Spikes(timestamps, sfreq=1., cell_names=names, cellinfo=cells,
                  waveform=waves, waveform_time=wave_time)


def read_events_nwb(fname, series='events', *, return_description=False):
    """Read all numeric markers from an NWB acquisition TimeSeries.

    Parameters
    ----------
    fname : path-like
        NWB 2.x HDF5 file.
    series : str
        Name of the acquisition TimeSeries that contains trigger codes.
    return_description : bool
        Also return the series' original description, which may explain codes.

    Returns
    -------
    events : ndarray
        Float64 rows (timestamp in seconds, zero, integer-valued code).
        The in-memory dtype metadata contains sfreq=1. Use these events with
        Spikes.epoch. MNE-Python itself requires integer sample indices.
    description : str
        Returned only when return_description=True.
    """
    with _open_nwb(fname) as io:
        from pynwb import TimeSeries

        acquisition = io.read().acquisition
        if series not in acquisition:
            raise ValueError(f'No NWB acquisition named {series!r}.')
        markers = acquisition[series]
        if not isinstance(markers, TimeSeries):
            raise ValueError(f'Acquisition {series!r} is not a TimeSeries.')
        codes = np.asarray(markers.data[:])
        if codes.ndim == 2 and codes.shape[1] == 1:
            codes = codes[:, 0]
        if (codes.ndim != 1 or codes.dtype.kind not in 'biuf'
                or not np.isfinite(codes).all()
                or not (codes == np.trunc(codes)).all()
                or (codes > 2**53).any() or (codes < -2**53).any()):
            raise ValueError('Expected one integer trigger code per event in '
                             'the exact float64 integer range.')
        events = np.zeros((len(codes), 3),
                          dtype=np.dtype('float64', metadata={'sfreq': 1.}))
        if markers.timestamps is None:
            events[:, 0] = (markers.starting_time
                            + np.arange(len(codes)) / markers.rate)
        else:
            events[:, 0] = markers.timestamps[:]
        events[:, 2] = codes
        description = markers.description
    return (events, description) if return_description else events


def read_intervals_nwb(fname, table='trials'):
    """Read a named NWB interval table as a pandas DataFrame.

    Parameters
    ----------
    fname : path-like
        NWB 2.x HDF5 file.
    table : str
        Table name under /intervals. Defaults to 'trials'.

    Returns
    -------
    intervals : pandas.DataFrame
        One row per interval, with the original NWB ID in the 'id' column.
        Start and stop times are in seconds on the NWB session clock.
    """
    with _open_nwb(fname) as io:
        intervals = io.read().intervals
        if table not in intervals:
            raise ValueError(f'No NWB interval table named {table!r}.')
        return intervals[table].to_dataframe().reset_index()
