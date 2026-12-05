import numpy as np
import pylabianca as pln
import pytest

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


def test_xcorr_matches_all_pairs_on_fieldtrip_recording():
    """Count the same spike pairs per lag bin as a full time-difference matrix."""
    _has_numba = has_numba()
    if _has_numba:
        from pylabianca._numba import (_xcorr_hist_auto_numba,
                                       _xcorr_hist_cross_numba)

    spk = pln.io.read_plexon_nex(pln.utils.get_fieldtrip_data(), waveform=False)
    spk_ep = spk.to_epochs()

    step = 0.01
    bins = np.arange(-0.2, 0.2, step=step) + (step / 2)

    # Limit the reference matrices to 1,000 spikes per neuron.
    times1 = spk_ep.time[1][:1000]
    times2 = spk_ep.time[3][:1000]
    expected_auto = simple_acorr_hist(times1, bins)
    expected_cross = simple_xcorr_hist(times1, times2, bins)
    np.testing.assert_array_equal(
        pln.spike_distance._xcorr_hist_auto_py(times1, bins), expected_auto)
    np.testing.assert_array_equal(
        pln.spike_distance._xcorr_hist_cross_py(times1, times2, bins),
        expected_cross)

    if _has_numba:
        np.testing.assert_array_equal(
            _xcorr_hist_auto_numba(times1, bins), expected_auto)
        np.testing.assert_array_equal(
            _xcorr_hist_cross_numba(times1, times2, bins), expected_cross)

        times_full = spk_ep.time[1]
        hist_full1 = pln.spike_distance._xcorr_hist_auto_py(times_full, bins)
        hist_full2 = _xcorr_hist_auto_numba(times_full, bins)
        np.testing.assert_array_equal(hist_full1, hist_full2)


@pytest.mark.parametrize('backend', ['numpy', 'numba'])
def test_xcorr_counts_simultaneous_spikes_across_neurons(backend):
    """Coincidences count across neurons, while self-pairs are excluded within A."""
    if backend == 'numba' and not has_numba():
        pytest.skip('numba is not installed')

    spikes = pln.Spikes([np.array([100, 105, 200, 300]),
                         np.array([100, 200, 305])], sfreq=1000.)
    bins = np.array([-7.5, -2.5, 2.5, 7.5]) / 1000

    # A and B coincide at 100 and 200 ms. The other pairs are 5 ms apart.
    cross = spikes.xcorr(0, 1, bins=bins, backend=backend)
    np.testing.assert_array_equal(cross.values[0], [1, 2, 1])

    # Within A, the 100 and 105 ms spikes contribute once in each direction.
    auto = spikes.xcorr(0, 0, bins=bins, backend=backend)
    np.testing.assert_array_equal(auto.values[0], [1, 0, 1])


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

    np.testing.assert_allclose(hist.lag.values, [-0.005, 0., 0.005])
    np.testing.assert_array_equal(hist.sel(cell='A x B'), [0, 0, 3])
    np.testing.assert_array_equal(hist.sel(cell='B x A'), [3, 0, 0])


def test_xcorr_lag_coordinates_are_bin_centers():
    """Each trial's peak is labelled with the center of the bin containing its lag."""
    time = [np.array([0., 0.]), np.array([0.1, 0.1])]
    trial = [np.array([0, 1]), np.array([0, 1])]
    spk = pln.SpikeEpochs(
        time, trial, time_limits=(-0.2, 0.2), n_trials=2)
    bins = np.array([-0.15, -0.05, 0.05, 0.15])

    xcorr = pln.spike_distance.xcorr_hist(
        spk, picks=[0], picks2=[1], bins=bins, backend='numpy')

    np.testing.assert_allclose(xcorr.lag.values, [-0.1, 0., 0.1])
    np.testing.assert_array_equal(
        xcorr.values[0, :2], [[0, 0, 1], [0, 0, 1]])
    peak_lag = xcorr.lag.values[xcorr.values[0, 0].argmax()]
    assert peak_lag == pytest.approx(0.1)
