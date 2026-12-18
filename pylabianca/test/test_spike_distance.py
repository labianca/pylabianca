import numpy as np
import pandas as pd
import pylabianca as pln
import pytest

from numpy.testing import assert_array_equal, assert_allclose
from pylabianca.utils import has_numba


def simple_acorr_hist(times, bins):
    n_times = len(times)
    dist = times[:, None] - times[None, :]
    idx = np.diag_indices(n_times)
    dist[idx] = np.nan
    hist, _ = np.histogram(dist.ravel(), bins)

    return hist


def simple_xcorr_hist(times1, times2, bins):
    dist = times2[:, None] - times1[None, :]
    hist, _ = np.histogram(dist.ravel(), bins)
    return hist


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_numpy_cross_hist_counts_pairs_across_batches(dtype):
    # Subtracting -1 from tiny rounds to 1, exactly the final bin edge.
    # Adding that edge to -1 gives zero, so an exact search would miss tiny.
    tiny = np.finfo(dtype).eps / 4
    a = np.array([-4, -1, -1, 0, 1, 5], dtype=dtype)
    b = np.array([-1, -tiny, 0, tiny, tiny, 1, 2], dtype=dtype)
    bins = np.array([-1., -0.75, 0., 0.25, 1.])
    expected = simple_xcorr_hist(a, b, bins)
    observed = pln.spike_distance._xcorr_hist_cross_py(a, b, bins, batch_size=3)
    assert_array_equal(observed, expected)


def test_xcorr_matches_all_pairs_on_fieldtrip_recording():
    """Count the spike pairs per lag bin as a full time-difference matrix."""
    _has_numba = has_numba()
    if _has_numba:
        from pylabianca._numba import (_xcorr_hist_auto_numba,
                                       _xcorr_hist_cross_numba)

    data_path = pln.utils.get_fieldtrip_data()
    spk = pln.io.read_plexon_nex(data_path, waveform=False)
    spk_ep = spk.to_epochs()

    step = 0.01
    bins = np.arange(-0.2, 0.2, step=step) + (step / 2)

    # Limit the reference matrices to 1,000 spikes per neuron.
    times1 = spk_ep.time[1][:1000]
    times2 = spk_ep.time[3][:1000]

    expected_auto = simple_acorr_hist(times1, bins)
    expected_cross = simple_xcorr_hist(times1, times2, bins)
    observed_auto = pln.spike_distance._xcorr_hist_auto_py(times1, bins)
    observed_cross = pln.spike_distance._xcorr_hist_cross_py(
        times1, times2, bins)

    assert_array_equal(observed_auto, expected_auto)
    assert_array_equal(observed_cross, expected_cross)

    if _has_numba:
        observed_auto_numba = _xcorr_hist_auto_numba(times1, bins)
        observed_cross_numba = _xcorr_hist_cross_numba(times1, times2, bins)
        assert_array_equal(observed_auto_numba, expected_auto)
        assert_array_equal(observed_cross_numba, expected_cross)

        times_full = spk_ep.time[1]
        hist_full1 = pln.spike_distance._xcorr_hist_auto_py(times_full, bins)
        hist_full2 = _xcorr_hist_auto_numba(times_full, bins)
        assert_array_equal(hist_full1, hist_full2)


@pytest.mark.skipif(not has_numba(), reason="requires numba")
@pytest.mark.parametrize('bins', [np.linspace(0., 1., 11),
                                  np.array([-0.5, 0., 0.1, 0.7, 1.])])
def test_numba_autocorr_respects_bin_edges(bins):
    from pylabianca._numba import _xcorr_hist_auto_numba

    # 0.6 falls just below the sixth interior edge made by linspace.
    # The two spikes at time zero are distinct, so they also form a pair.
    times = np.array([0., 0., 0.6, 1.])
    assert_array_equal(_xcorr_hist_auto_numba(times, bins),
                       simple_acorr_hist(times, bins))


@pytest.mark.parametrize('backend', ['numpy', 'numba'])
def test_xcorr_counts_simultaneous_spikes_across_neurons(backend):
    """Coincidences across neurons, while self-pairs are excluded within A."""
    if backend == 'numba' and not has_numba():
        pytest.skip('numba is not installed')

    spikes = pln.Spikes([np.array([100, 105, 200, 300]),
                         np.array([100, 200, 305])], sfreq=1000.)

    # A and B coincide at 100 and 200 ms. The other pairs are 5 ms apart.
    bins = np.array([-7.5, -2.5, 2.5, 7.5]) / 1000
    cross = spikes.xcorr(0, 1, bins=bins, backend=backend)
    assert_array_equal(cross.values[0], [1, 2, 1])

    # Within A, the 100 and 105 ms spikes contribute once in each direction.
    auto = spikes.xcorr(0, 0, bins=bins, backend=backend)
    assert_array_equal(auto.values[0], [1, 0, 1])


@pytest.mark.parametrize('backend', ['numpy', 'numba'])
def test_xcorr_lag_sign_follows_pair_order(backend):
    """When B follows A by 5 ms, reversing the pair moves the peak to −5 ms."""
    if backend == 'numba' and not has_numba():
        pytest.skip('numba is not installed')

    times_a = np.array([100, 200, 300])
    spikes = pln.Spikes([times_a, times_a + 5], sfreq=1000.,
                        cell_names=['A', 'B'])
    bins = np.array([-7.5, -2.5, 2.5, 7.5]) / 1000
    hist = spikes.xcorr(['A', 'B'], ['B', 'A'], bins=bins, backend=backend)

    assert_allclose(hist.lag.values, [-0.005, 0., 0.005])
    assert_array_equal(hist.sel(cell='A x B'), [0, 0, 3])
    assert_array_equal(hist.sel(cell='B x A'), [3, 0, 0])


def test_xcorr_lag_coordinates_are_bin_centers():
    """Each lag coordinate is the midpoint of its histogram bin."""
    time = [np.array([0., 0.]), np.array([0.1, 0.1])]
    trial = [np.array([0, 1]), np.array([0, 1])]
    spk = pln.SpikeEpochs(
        time, trial, time_limits=(-0.2, 0.2), n_trials=2)

    bins = np.array([-0.15, -0.05, 0.05, 0.15])
    xcorr = pln.spike_distance.xcorr_hist(
        spk, picks=[0], picks2=[1], bins=bins, backend='numpy')

    assert_allclose(xcorr.lag.values, [-0.1, 0., 0.1])
    assert_array_equal(xcorr.values[0], [[0, 0, 1], [0, 0, 1]])

    peak_lag = xcorr.lag.values[xcorr.values[0, 0].argmax()]
    assert peak_lag == pytest.approx(0.1)


@pytest.mark.parametrize('mismatch', [False, True])
def test_xcorr_retains_ordered_pair_metadata(mismatch):
    names = ['A', 'x'] if mismatch else ['A', 'B']
    cellinfo = pd.DataFrame({'region': ['HIP', 'AMY'], 'name': names,
                             'idx': [10, 20]})
    spikes = pln.Spikes([np.array([10, 20]), np.array([15, 25])],
                        sfreq=1000., cell_names=['A', 'B'], cellinfo=cellinfo)
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        hist = spikes.xcorr(['A', 'A', 'B'], ['A', 'B', 'A'], backend='numpy')

    assert_array_equal(hist.cell1_region, ['HIP', 'HIP', 'AMY'])
    assert_array_equal(hist.cell2_region, ['HIP', 'AMY', 'HIP'])
    assert_array_equal(hist.cell2_name, ['A', 'B', 'A'])
    assert 'cell2_info_name' not in hist.coords
    assert_array_equal(hist.cell2_info_idx, [10, 20, 10])
    messages = [w for w in caught if "Ignoring cellinfo['name']" in str(w.message)]
    assert len(messages) == int(mismatch)
