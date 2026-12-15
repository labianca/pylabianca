import numpy as np
import pandas as pd
from scipy import stats
import xarray as xr

import pylabianca as pln
from pylabianca.analysis import (
    _symmetric_window_samples, _gauss_kernel_samples)
from pylabianca.testing import random_spikes, random_xarray
from pylabianca.selectivity import (
    compute_selectivity_continuous, compute_selectivity_multisession)

import pytest


def _get_frate():
    """Build two time points of firing rates for three unequal trial groups."""
    trial_groups = np.array(['A'] * 3 + ['B'] * 2 + ['C'] * 4)

    data = np.array([
        [1.0, 1.5], [2.0, 2.5], [3.0, 3.5], [4.5, 4.0], [5.5, 5.0],
        [7.0, 5.5], [8.0, 6.0], [9.0, 6.5], [10.0, 7.0]])
    frate = xr.DataArray(
        data, name='data', dims=['trial', 'time'],
        coords={'time': [0.0, 0.25], 'cond': ('trial', trial_groups)}
    )
    return frate


def _statsmodels_effect_sizes(frate):
    """Get eta and omega squared from statsmodels for one cell and time point."""
    pytest.importorskip('statsmodels')
    from statsmodels.formula.api import ols
    from statsmodels.stats.oneway import _fstat2effectsize

    trials = frate.to_dataframe(name='rate').dropna(subset=['rate', 'cond'])
    model = ols('rate ~ C(cond)', data=trials).fit()
    return _fstat2effectsize(model.fvalue, (model.df_model, model.df_resid))


def test_selectivity_continuous():
    """Test continuous selectivity defaults and metadata inheritance."""
    spk_epochs = random_spikes(
        n_cells=20, n_trials=60, n_spikes=(10, 50))

    # add metadata
    emotions = np.array(['sad', 'happy', 'neutral'])
    emo = np.random.choice(emotions, size=60)
    spk_epochs.metadata = pd.DataFrame({'emo': emo})

    # compute firing rate in one window
    fr = spk_epochs.spike_rate(tmin=0.1, tmax=1.1, step=False)
    fr = np.sqrt(fr)

    results = compute_selectivity_continuous(
        fr, compare='emo', n_perm=5_000, n_jobs=4
    )

    # we shouldn't have too many selective cells
    # (because we don't simulate the effect)
    selective = (results['stat'] > results['thresh']).values
    assert selective.mean() <= 0.25

    # make sure the thresholds are correct
    percentiles = np.percentile(results['dist'], 95, axis=0)
    assert (results['thresh'] == percentiles).all().item()

    # simulate the effect in some cells and test again
    selective_should_be = [0, 2, 3, 17]
    for cell_idx in selective_should_be:
        pick_cond = np.random.choice([0, 1, 2])
        cond_mask = emo == emotions[pick_cond]
        cond_idx = np.where(cond_mask)[0]
        n_tri = len(cond_idx)
        effect = np.random.rand(n_tri) * 2 + 0.5
        fr[cell_idx, cond_idx] += effect

    results = compute_selectivity_continuous(
        fr, compare='emo', n_perm=10_000, n_jobs=4)

    # at least 3 out of 4 should be in the selective list
    selective_are = np.where((results['stat'] > results['thresh']).values)[0]
    assert np.isin(selective_should_be, selective_are).mean() > 0.7

    # add cellinfo and make sure it is retained in results
    n_cells = spk_epochs.n_units()
    cell_types = ['A', 'B', 'C']
    regions = ['AMY', 'HIP']

    cellinfo = pd.DataFrame(
        {'cell_type': np.random.choice(cell_types, size=n_cells),
        'region': np.random.choice(regions, size=n_cells)})
    spk_epochs.cellinfo = cellinfo

    fr = spk_epochs.spike_rate(tmin=0.1, tmax=1.1, step=False)
    results = compute_selectivity_continuous(
        fr, compare='emo', n_perm=10, n_jobs=1)

    for key in results.keys():
        assert all([coo in results[key].coords for coo in cellinfo.columns])

    # test also in time with two conditions
    spk = random_spikes(n_cells=1, n_trials=50, n_spikes=(5, 15))

    # add metadata
    spk.metadata = pd.DataFrame(
        {'cond': np.concatenate([np.ones(25), np.ones(25) * 2])}
    )
    fr = spk.spike_density(fwhm=0.2, sfreq=100.)

    sel = pln.selectivity.compute_selectivity_continuous(
        fr, compare='cond', n_jobs=2)

    # we shouldn't have too many selective (abs(tval) > 2) cells
    assert np.abs(np.abs(sel['thresh']).mean() - 2).item() < 0.12
    assert sel['stat'].shape[-1] == fr.shape[-1]
    assert sel['stat'].shape[0] == fr.shape[0]


def test_selectivity_continuous_auto_stat_fun_is_default():
    """Test that explicit auto stat_fun matches the default statistic."""
    fr = random_xarray(
        3, 12, 4, trial_condition_levels=['A', 'B'], signal=0.4,
        random_state=11)

    sel_default = compute_selectivity_continuous(
        fr, compare='cond', n_perm=0)
    sel_auto = compute_selectivity_continuous(
        fr, compare='cond', n_perm=0, stat_fun='auto')

    assert sel_default.equals(sel_auto)


def test_selectivity_continuous_kruskal_matches_scipy():
    """Test Kruskal selectivity statistic against SciPy reference."""
    fr = random_xarray(
        4, 15, 5, trial_condition_levels=['A', 'B', 'C'], signal=0.5,
        random_state=12)
    fr_tr = fr.transpose('trial', 'cell', 'time')
    arrs = [arr.values for _, arr in fr_tr.groupby('cond')]
    expected = stats.kruskal(*arrs, axis=0).statistic

    sel = compute_selectivity_continuous(
        fr, compare='cond', n_perm=0, stat_fun='kruskal')

    np.testing.assert_allclose(sel['stat'].values, expected)
    assert sel['stat'].dims == ('cell', 'time')
    assert sel['stat'].attrs['unit'] == 'H'


def test_selectivity_continuous_kruskal_permutation_output():
    """Test Kruskal permutation output dimensions and positive threshold."""
    fr = random_xarray(
        3, 12, 4, trial_condition_levels=['A', 'B', 'C'], signal=0.5,
        random_state=13)

    sel = compute_selectivity_continuous(
        fr, compare='cond', n_perm=20, stat_fun='kruskal')

    assert sel['dist'].dims == ('perm', 'cell', 'time')
    assert sel['thresh'].dims == ('cell', 'time')
    assert 'tail' not in sel['thresh'].dims
    assert sel['dist'].shape == (20, 3, 4)
    is_expected = sel['thresh'] == np.percentile(sel['dist'], 95, axis=0)
    assert is_expected.all().item()


def test_selectivity_continuous_rejects_unknown_stat_fun():
    """Test that unknown selectivity statistics raise a clear error."""
    fr = random_xarray(
        2, 8, 3, trial_condition_levels=['A', 'B'], signal=0.5,
        random_state=14)

    with pytest.raises(ValueError, match='stat_fun must be'):
        compute_selectivity_continuous(
            fr, compare='cond', n_perm=0, stat_fun='lieber_biber')


def test_cluster_based_selectivity():
    """Test cluster-based selectivity and cellinfo propagation."""
    # arguments used in assess_selectivity to filter obtained clusters
    asses_args = dict(min_cluster_p=0.01, window_of_interest=(0.25, 0.75),
        min_time_in_window=0.15, min_depth_of_selectivity=0.15, min_pev=0.1,
        min_peak_pev=0.12, min_FR_vs_baseline=1.25, min_FR_preferred=4.5)

    metadata = pd.DataFrame(
        {'cond': np.concatenate([np.ones(25), np.ones(25) * 2])}
    )
    cellinfo = pd.DataFrame(
        {'cell_type': ['A'], 'region': ['AMY'], 'quality': [0.78]}
    )

    has_clusters = True
    while has_clusters:
        # create random spikes
        spk = random_spikes(n_cells=1, n_trials=50, n_spikes=(5, 15))

        # add metadata and cellinfo
        spk.metadata = metadata
        spk.cellinfo = cellinfo
        fr_orig = spk.spike_density(fwhm=0.2)

        # make sure there are no effects in the original data
        df_no_effect = pln.selectivity.cluster_based_selectivity(
            fr_orig, 'cond', n_permutations=250, calculate_pev=True,
            calculate_peak_pev=True)
        df_no_effect = pln.selectivity.assess_selectivity(
            df_no_effect, **asses_args)

        has_any_clusters = df_no_effect.shape[0] > 0
        has_clusters = has_any_clusters and (df_no_effect.selective.sum() == 0)

    # add effect to one condition
    window, _ = _symmetric_window_samples(winlen=1., sfreq=500.)
    gauss = _gauss_kernel_samples(window, gauss_sd=100)
    gauss /= gauss.max()
    n_gauss = len(gauss)

    cond_sel = np.where(fr_orig.cond == 1)[0]
    effect = np.random.randint(low=4, high=10, size=len(cond_sel))
    effect = np.tile(effect[:, None], [1, n_gauss])[None, :, :] * gauss

    fr_effect = fr_orig.copy()
    zero_idx = pln.utils.find_index(fr_orig.time.values, 0)[0]
    fr_effect[:, cond_sel, zero_idx:zero_idx + n_gauss:] += effect

    # test that effect is present
    df = pln.selectivity.cluster_based_selectivity(
        fr_effect, 'cond', n_permutations=250, calculate_pev=True,
        calculate_peak_pev=True, copy_cellinfo=['region', 'quality'])

    msk = df.pval < 0.05
    assert msk.any()

    # make sure relevant cellinfo columns were copied
    assert 'region' in df.columns
    assert 'quality' in df.columns
    assert np.unique(df.region)[0] == 'AMY'
    assert np.isclose(df.quality[0], 0.78)

    # "int_toi" and "selective" columns are added by assess_selectivity
    # function, so they should not be present in the original data
    assert 'in_toi' not in df.columns
    assert 'selective' not in df.columns

    df = pln.selectivity.assess_selectivity(df, **asses_args)
    assert 'in_toi' in df.columns
    assert 'selective' in df.columns
    assert df.selective.sum() == 1
    clst_idx = df.pval.argmin()
    assert np.where(df.selective)[0][0] == clst_idx

    pref = eval(df.preferred[clst_idx])
    assert pref == [0]
    assert df.n_preferred[clst_idx] == 1


def test_threshold_selectivity():
    """Check selectivity masks for scalar and tail-specific thresholds."""
    # create data
    n_cells, n_times = 10, 120
    times = np.linspace(-0.25, 1., num=n_times)
    sel_data = np.random.randn(n_cells, n_times)
    sel = xr.DataArray(sel_data, dims=['cell', 'time'], coords={'time': times})

    # test with a scalar threshold
    thresh1 = 1.85
    sel_bool = pln.selectivity.threshold_selectivity(sel, thresh1)
    assert (sel_bool.data == (np.abs(sel.data) > thresh1)).all()

    # create a threshold array (pos and neg tail)
    thresh_pos = 1 + np.random.rand(n_cells, n_times)
    thresh_neg = (1 + np.random.rand(n_cells, n_times)) * -1
    thresh = xr.DataArray(
        np.stack([thresh_pos, thresh_neg], axis=0),
        dims=['tail', 'cell', 'time'],
        coords={'tail': ['pos', 'neg'], 'time': times})

    # use both tails
    expected_bool = (sel.data > thresh_pos) | (sel.data < thresh_neg)
    sel_bool = pln.selectivity.threshold_selectivity(sel, thresh)
    assert (sel_bool.data == expected_bool).all()

    # only pos tail:
    expected_bool = sel.data > thresh_pos
    sel_bool = pln.selectivity.threshold_selectivity(sel, thresh.sel(tail='pos'))
    assert (sel_bool.data == expected_bool).all()

    # only neg tail:
    expected_bool = sel.data < thresh_neg
    sel_bool = pln.selectivity.threshold_selectivity(sel, thresh.sel(tail='neg'))
    assert (sel_bool.data == expected_bool).all()

    # raises error when trying to use a vector without labels (not an xarray):
    with pytest.raises(ValueError, match='Threshold must be '):
        pln.selectivity.threshold_selectivity(sel, thresh_pos)


def test_compute_percent_selective():
    """Check selective-cell percentages and their permutation distribution."""
    # create cell x time data
    n_cells, n_times = 10, 120
    times = np.linspace(-0.25, 1., num=n_times)
    sel_data = np.random.randn(n_cells, n_times)
    sel = xr.DataArray(sel_data, dims=['cell', 'time'], coords={'time': times})

    # if only selectivity is passed, it must be boolean
    with pytest.raises(TypeError, match='must be a boolean array'):
        perc = pln.selectivity.compute_percent_selective(sel)

    # threshold selectivity to get a boolean array
    thresh1 = 1.85
    sel_bool = pln.selectivity.threshold_selectivity(sel, thresh1)

    # compute_percent_selective requires xarray as input
    with pytest.raises(TypeError, match='must be an xarray'):
        perc = pln.selectivity.compute_percent_selective(sel_bool.data)

    # works with boolean xarray
    perc = pln.selectivity.compute_percent_selective(sel_bool)

    # same as expected values
    perc_exp = sel_bool.mean(dim='cell') * 100.
    assert perc.dims == ('time',)
    assert (perc.data == perc_exp).all()

    # passing selectivity + threshold
    # -> the same as passing bool after threshold_selectivity
    perc2 = pln.selectivity.compute_percent_selective(
        sel, thresh1)
    assert (perc == perc2).all()

    # boolean selectivity with null distribution
    n_perm = 100
    distr = np.random.randn(n_perm, n_cells, n_times) > thresh1
    distr = xr.DataArray(distr, dims=['perm', 'cell', 'time'],
                         coords={'time': times})

    perc_bool = pln.selectivity.compute_percent_selective(
        sel_bool, dist=distr)
    assert perc_bool['stat'].dims == ('time',)
    assert perc_bool['stat'].shape == (n_times,)
    assert perc_bool['dist'].dims == ('perm', 'time')
    assert perc_bool['dist'].shape == (n_perm, n_times)
    assert 'pval' in perc_bool
    assert 'thresh' in perc_bool
    assert 'dist' in perc_bool
    assert (perc_bool['pval'] > 0.).any()

    # using groupby
    anat = np.array(['AMY'] * 4 + ['HIP'] * 6)
    sel_anat = sel.assign_coords(anat=('cell', anat))
    perc3 = pln.selectivity.compute_percent_selective(
        sel_anat, thresh1, groupby='anat')

    expected_amy = (np.abs(sel_anat.data[:4]) > thresh1).mean(axis=0) * 100.
    expected_hip = (np.abs(sel_anat.data[4:]) > thresh1).mean(axis=0) * 100.

    assert (perc3.sel(anat='AMY').data == expected_amy).all()
    assert (perc3.sel(anat='HIP').data == expected_hip).all()

    # error when no 'cell' dimension
    sel_data2 = np.random.randn(n_cells, n_times)
    sel2 = xr.DataArray(sel_data2, dims=['channel', 'time'],
                        coords={'time': times})
    with pytest.raises(ValueError, match='must contain "cell" dimension'):
        pln.selectivity.compute_percent_selective(sel2, thresh1)

    # passing permutation distribution
    n_perm = 250
    perm = np.random.randn(n_perm, n_cells, n_times) * 0.75
    perm = xr.DataArray(perm, dims=['perm', 'cell', 'time'],
                        coords={'time': times})

    perc = pln.selectivity.compute_percent_selective(
            sel, threshold=thresh1, dist=perm)
    assert (perc.stat > perc.thresh).mean(dim='time').item() > 0.035

    # passing a Dataset with selectivity and permutations
    ds = xr.Dataset({'stat': sel, 'dist': perm})
    perc_ds = pln.selectivity.compute_percent_selective(
        ds, threshold=thresh1
    )

    are_same = (perc_ds == perc).all()
    for key in ['stat', 'thresh', 'dist']:
        assert are_same[key].item()

    perc_ds = pln.selectivity.compute_percent_selective(
        ds, percentile=5)

    assert (perc_ds.stat > perc_ds.thresh).mean(dim='time').item() > 0.05

    # various percentile issues
    # null distribution must be given
    with pytest.raises(ValueError, match='requires a null distribution'):
        pln.selectivity.compute_percent_selective(
            sel, percentile=5)

    msg = 'Percentile must be between 0 and 100.'
    with pytest.raises(ValueError, match=msg):
        pln.selectivity.compute_percent_selective(
            ds, percentile=-2)
    with pytest.raises(ValueError, match=msg):
        pln.selectivity.compute_percent_selective(
            ds, percentile=101)

    msg = 'Tail must be '
    with pytest.raises(ValueError, match=msg):
        pln.selectivity.compute_percent_selective(
            ds, percentile=5, tail='booth')

    # make sure a warning is raise for percentile < 1
    with pytest.warns(UserWarning, match='Percentile is very low'):
        pln.selectivity.compute_percent_selective(
            ds, percentile=0.05)

    msg = 'The distribution does not contain negative values.'
    ds_perm = ds['dist'].copy()
    ds_perm.data[ds_perm.data < 0] = 0
    ds = ds.assign(dist=ds_perm)
    with pytest.warns(UserWarning, match=msg):
        perc = pln.selectivity.compute_percent_selective(
            ds, percentile=5, tail='both')


def test_selectivity_multisession():
    """Check that pooled results retain every cell and its session."""
    from pylabianca.testing import random_multisession_xarray

    n_sessions = 6
    frs = random_multisession_xarray(
        n_sessions, cells_per_session=(5, 25), out='fr')
    n_cells = {ses: fr.cell.shape[0] for ses, fr in frs.items()}
    sel = compute_selectivity_multisession(
        frs, compare='emo', n_perm=100, n_jobs=n_sessions
    )

    # make sure we have expected dimensions
    assert sel['stat'].dims == ('cell',)
    assert sel['dist'].dims == ('perm', 'cell',)

    # make sure we have the right number of cells
    n_sum_cells = np.sum([fr.cell.shape[0] for fr in frs.values()])
    assert sel['stat'].shape[0] == n_sum_cells
    assert sel['dist'].shape[1] == n_sum_cells

    # make sure we have all sessions and cells per session
    session_ids = frs.keys()
    for ses_id in session_ids:
        msk = ses_id == sel.coords['sub'].values
        assert msk.any()
        assert msk.sum() == n_cells[ses_id]


def test_explained_variance_matches_statsmodels():
    """Compare eta and omega squared with statsmodels at each time point."""
    frate = _get_frate()
    eta = pln.selectivity.explained_variance(frate, 'cond', kind='eta')
    omega = pln.selectivity.explained_variance(frate, 'cond', kind='omega')

    for time in frate.time:
        expected = _statsmodels_effect_sizes(frate.sel(time=time))
        assert eta.sel(time=time).item() == pytest.approx(expected.eta2)
        assert omega.sel(time=time).item() == pytest.approx(expected.omega2)
    assert eta.name == 'eta squared'
    assert omega.name == 'omega squared'


def test_explained_variance_matches_pingouin_eta_squared():
    """Compare eta squared with Pingouin's estimate at each time point."""
    pg = pytest.importorskip(
        'pingouin', reason='Pingouin provides a second reference for eta squared')

    frate = _get_frate()
    eta = pln.selectivity.explained_variance(frate, 'cond', kind='eta')

    eta_expected = []
    for time_idx in range(frate.sizes['time']):
        long_df = frate.isel(time=time_idx).to_dataframe().reset_index()
        pg_eta = pg.anova(
            data=long_df, dv='data', between='cond', effsize='n2'
        ).loc[0, 'n2']
        eta_expected.append(pg_eta)

    np.testing.assert_allclose(eta.values, eta_expected)


def test_depth_of_selectivity():
    """Check selectivity depth for uniform, selective, and silent responses."""
    trial_groups = np.array(['A', 'A', 'B', 'B', 'C', 'C'])
    baseline = np.array([2.0, 2.5, 2.0, 2.5, 2.0, 2.5])

    with_effect = baseline.copy()
    with_effect[:2] += 6.0

    frate = xr.DataArray(
        np.stack([baseline, with_effect], axis=1), dims=['trial', 'time'],
        coords={'time': [0.0, 0.25], 'cond': ('trial', trial_groups)}
    )

    dos, avg_by_probe = pln.selectivity.depth_of_selectivity(frate, 'cond')

    assert dos.sel(time=0.0).item() == pytest.approx(0.0)
    assert dos.sel(time=0.25).item() > dos.sel(time=0.0).item()
    assert avg_by_probe.dims == ('cond', 'time')

    selective = xr.DataArray(
        [5.0, 5.0, 0.0, 0.0, 0.0, 0.0],
        dims=['trial'], coords={'cond': ('trial', trial_groups)}
    )
    dos_selective, avg_selective = pln.selectivity.depth_of_selectivity(
        selective, 'cond')
    assert dos_selective.item() == pytest.approx(1.0)
    np.testing.assert_allclose(avg_selective.values, [5.0, 0.0, 0.0])

    zeros = xr.DataArray(
        np.zeros(trial_groups.size), dims=['trial'],
        coords={'cond': ('trial', trial_groups)}
    )
    zero_dos, zero_avg = pln.selectivity.depth_of_selectivity(zeros, 'cond')
    assert zero_dos == 0
    np.testing.assert_allclose(zero_avg.values, 0.0)


@pytest.mark.parametrize('kind', ['eta', 'omega'])
def test_explained_variance_multiple_cells(kind):
    """Check that each effect size matches an ANOVA on that cell's valid trials."""
    frate = _get_frate()
    second = frate.copy()
    # Remove one observation each from A and B at the first time point. The
    # second cell's effect size should use the reduced trial counts as weights.
    second.values[[0, 3], 0] = np.nan
    # At the second time point, remove every observation of condition C for
    # the second cell. Its result should match an ANOVA on A and B, while
    # the first cell's result should still match an ANOVA on A, B, and C.
    second.values[5:, 1] = np.nan
    cells = xr.IndexVariable('cell', ['first', 'second'])
    data = xr.concat([frate, second], dim=cells).transpose('time', 'trial', 'cell')
    # Remove a shared condition label. Neither cell can assign that trial to
    # a group, so both effect sizes should exclude it.
    labels = data.cond.values.astype(object)
    labels[1] = None
    data = data.assign_coords(cond=('trial', labels))

    result = pln.explained_variance(data, 'cond', kind=kind)
    assert result.dims == ('time', 'cell')
    xr.testing.assert_identical(result.cell, data.cell)
    xr.testing.assert_identical(result.time, data.time)
    for time in data.time:
        for cell in data.cell:
            expected = _statsmodels_effect_sizes(data.sel(time=time, cell=cell))
            reference = expected.eta2 if kind == 'eta' else expected.omega2
            assert result.sel(time=time, cell=cell).item() == pytest.approx(reference)


@pytest.mark.parametrize('kind', ['eta', 'omega'])
def test_explained_variance_undefined(kind):
    """Check when constant rates or insufficient data yield undefined effects."""
    frate = _get_frate().isel(time=0)
    constant = xr.full_like(frate, 0.1)
    one_group = frate.where(frate.cond == 'A')
    no_labels = frate.assign_coords(cond=('trial', [np.nan] * frate.size))
    for arr in (constant, one_group, no_labels):
        result = pln.explained_variance(arr, 'cond', kind=kind)
        assert np.isnan(result.item())
        assert result.name == f'{kind} squared'

    # With one trial per category, expect NaN for omega squared because
    # within-category variance cannot be estimated (zero residual degrees of
    # freedom). Expect 1 for eta squared because all variation is between groups.
    singletons = frate.isel(trial=[0, 3, 5])
    result = pln.explained_variance(singletons, 'cond', kind=kind)
    if kind == 'omega':
        assert np.isnan(result.item())
    else:
        assert result.item() == pytest.approx(1.0)


def test_depth_of_selectivity_multiple_cells():
    """Check per-cell depth and category means with silent and missing rates."""
    frate = xr.DataArray(
        [[6., 4., 0., 1.], [6., 4., 0., 1.], [0., 4., 0., np.nan],
         [0., 4., 0., np.nan], [0., 4., 0., 2.], [0., 4., 0., 2.]],
        dims=['trial', 'cell'],
        coords={'cond': ('trial', list('AABBCC')),
                'cell': ['selective', 'uniform', 'silent', 'incomplete']}
    )
    dos, avg = pln.depth_of_selectivity(frate, 'cond')
    expected = xr.DataArray([1., 0., 0., np.nan], dims='cell',
                            coords={'cell': frate.cell})
    xr.testing.assert_allclose(dos, expected)
    assert avg.dims == ('cond', 'cell')
    # The two trials in each condition are identical, so the first of each
    # pair gives the expected condition mean for every cell.
    np.testing.assert_allclose(avg, frate.values[::2])
