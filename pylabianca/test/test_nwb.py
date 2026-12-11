from datetime import datetime, timezone

import h5py
import numpy as np
import pytest

import pylabianca as pln


@pytest.fixture
def nwb_path(tmp_path):
    pynwb = pytest.importorskip('pynwb')
    from pynwb.misc import Units

    nwb = pynwb.NWBFile('session', 'example', datetime.now(timezone.utc))
    device = nwb.create_device('amplifier')
    group = nwb.create_electrode_group('wire', 'microwire', 'MTL', device)
    for idx, location in [(15, 'hippocampus'), (67, 'amygdala')]:
        nwb.add_electrode(id=idx, location=location, group=group)

    nwb.units = Units(name='units', waveform_rate=2000., waveform_unit='volts')
    nwb.add_unit_column('quality', 'sorting metric')
    for idx, times, electrode in [(84, [0.975312345, 1.075123456], 1),
                                  (31, [1.910123456], 0)]:
        waves = np.arange(len(times) * 3.).reshape(len(times), 1, 3)
        nwb.add_unit(id=idx, spike_times=times, electrodes=[electrode],
                     quality=0.8, waveforms=waves,
                     waveform_mean=waves[:, 0, :].mean(axis=0))

    nwb.add_trial_column('loads', 'memory load')
    nwb.add_trial(id=9, start_time=0.75, stop_time=1.6, loads=2)
    nwb.add_trial(id=15, start_time=1.8, stop_time=3.0, loads=1)
    nwb.add_epoch(start_time=0., stop_time=4., tags=['task'])

    nwb.add_acquisition(pynwb.TimeSeries(
        name='events', data=[11, 6, 8], timestamps=[0.99, 1.05, 2.001],
        unit='code', description='11 fixation, 6 maintenance, 8 response'))
    nwb.add_acquisition(pynwb.TimeSeries(
        name='regular', data=[1, 2], starting_time=0.125, rate=8.,
        unit='code'))

    path = tmp_path / 'session.nwb'
    with pynwb.NWBHDF5IO(str(path), 'w') as io:
        io.write(nwb)
    return path


def test_read_nwb(nwb_path, monkeypatch):
    getitem = h5py.Dataset.__getitem__

    def skip_waveforms(dataset, selection):
        if dataset.name in ('/units/waveforms', '/units/waveforms_index',
                            '/units/waveforms_index_index',
                            '/units/waveform_mean'):
            pytest.fail(f'Unexpected waveform read from {dataset.name}')
        return getitem(dataset, selection)

    with monkeypatch.context() as patch:
        patch.setattr(h5py.Dataset, '__getitem__', skip_waveforms)
        spk = pln.io.read_nwb(nwb_path)

    assert spk.sfreq == 1. and spk.waveform is None
    np.testing.assert_array_equal(
        spk.timestamps[0], [0.975312345, 1.075123456])
    assert spk.cellinfo.id.tolist() == [84, 31]
    assert spk.cellinfo.electrode_id.tolist() == [67, 15]
    assert spk.cellinfo.location.tolist() == ['amygdala', 'hippocampus']
    assert spk.cellinfo.quality.tolist() == [0.8, 0.8]
    assert 'waveform_mean' not in spk.cellinfo

    with_waves = pln.io.read_nwb(nwb_path, waveform=True)
    np.testing.assert_array_equal(
        with_waves.waveform[0], np.arange(6).reshape(2, 3))
    np.testing.assert_array_equal(with_waves.waveform_time, [0., 0.5, 1.])


def test_read_events_nwb(nwb_path):
    events, legend = pln.io.read_events_nwb(nwb_path, return_description=True)
    expected = [[0.99, 0, 11], [1.05, 0, 6], [2.001, 0, 8]]
    np.testing.assert_array_equal(events, expected)
    assert legend == '11 fixation, 6 maintenance, 8 response'

    spk = pln.io.read_nwb(nwb_path, waveform=True)
    assert events.dtype.metadata['sfreq'] == spk.sfreq
    epochs = spk.epoch(events, event_id=6, tmin=-0.1, tmax=0.1,
                       keep_timestamps=True)
    np.testing.assert_array_equal(epochs.timestamps[0], spk.timestamps[0])
    np.testing.assert_allclose(epochs.time[0], [-0.074687655, 0.025123456])
    assert len(epochs.timestamps[1]) == 0

    regular = pln.io.read_events_nwb(nwb_path, series='regular')
    np.testing.assert_array_equal(regular, [[0.125, 0, 1], [0.25, 0, 2]])

    with pytest.raises(ValueError, match='No NWB acquisition'):
        pln.io.read_events_nwb(nwb_path, 'absent')


def test_read_intervals_nwb(nwb_path):
    trials = pln.io.read_intervals_nwb(nwb_path)
    assert trials.to_dict('list') == dict(id=[9, 15], start_time=[0.75, 1.8],
                                          stop_time=[1.6, 3.], loads=[2, 1])
    assert pln.io.read_intervals_nwb(nwb_path, 'epochs').tags[0] == ['task']

    with pytest.raises(ValueError, match='No NWB interval table'):
        pln.io.read_intervals_nwb(nwb_path, 'absent')


def test_matnwb_waveform_layout(nwb_path):
    # The Sternberg files index spikes within one electrode per unit.
    with h5py.File(nwb_path, 'r+') as file:
        units = file['units']
        attrs = dict(units['waveforms_index'].attrs)
        del units['waveforms_index']
        inner = units.create_dataset('waveforms_index', data=[2, 3])
        inner.attrs.update(attrs)

        outer = units['waveforms_index_index']
        outer.attrs.modify('target', inner.ref)
        outer[:] = [1, 2]

        names = list(units.attrs['colnames'])
        names.remove('waveforms')
        del units.attrs['colnames']
        units.attrs['colnames'] = names

    waves = pln.io.read_nwb(nwb_path, waveform=True).waveform
    np.testing.assert_array_equal(waves[0], np.arange(6).reshape(2, 3))
    assert waves[1].shape == (1, 3)


def test_mismatched_waveform_index(nwb_path):
    # The total matches, but one waveform belongs to the wrong unit.
    with h5py.File(nwb_path, 'r+') as file:
        file['units/waveforms_index_index'][:] = [1, 3]

    with pytest.raises(ValueError, match='one single-electrode waveform'):
        pln.io.read_nwb(nwb_path, waveform=True)
