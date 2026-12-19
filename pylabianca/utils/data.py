import os
import os.path as op


def get_data_path():
    """Return the local pylabianca data directory, creating it if needed.

    Returns
    -------
    path : str
        Absolute path to ``~/pylabianca_data``.
    """
    home_dir = os.path.expanduser('~')
    data_dir = 'pylabianca_data'
    full_data_dir = op.join(home_dir, data_dir)
    has_data_dir = op.exists(full_data_dir)

    if not has_data_dir:
        os.mkdir(full_data_dir)

    return full_data_dir


def get_fieldtrip_data():
    """Fetch the recording used in the FieldTrip spike tutorials.

    Returns
    -------
    fname : str
        Cached ``p029_sort_final_01.nex`` NeuroExplorer file containing
        spike timestamps, waveforms, task events, and continuous signals.

    Notes
    -----
    A checksum-verified copy is cached in the directory returned by
    :func:`get_data_path`. See the FieldTrip
    `spike-field tutorial <https://www.fieldtriptoolbox.org/tutorial/intracranial/spikefield/>`_.
    """
    import pooch

    data_path = get_data_path()
    ft_url = ('https://download.fieldtriptoolbox.org/tutorial/spike/p029_'
              'sort_final_01.nex')
    known_hash = ('4ae4ed2a9613cde884b62d8c5713c418cff5f4a57c8968a3886'
                  'db1e9991a81c9')
    fname = pooch.retrieve(
        url=ft_url, known_hash=known_hash,
        fname='p029_sort_final_01.nex', path=data_path
    )
    return fname


def get_fieldtrip_metadata():
    """Fetch trial annotations for the FieldTrip spike tutorial recording.

    Returns
    -------
    fname : str
        Cached ``monkey_stim.csv`` table derived from recording events and
        the task description. Each row represents one behavioral trial.
        Select rows with ``has_stimon`` to match stimulus-onset epochs.

    Notes
    -----
    A checksum-verified copy is cached in the directory returned by
    :func:`get_data_path`. See the FieldTrip
    `spike-field tutorial <https://www.fieldtriptoolbox.org/tutorial/intracranial/spikefield/>`_.
    """
    import pooch

    data_path = get_data_path()
    file_url = ('https://www.dropbox.com/scl/fi/0snol5gx92kpzm1aqmb6f/monkey'
                '_stim.csv?rlkey=pfqcjg2tuaevbfjgntak5r7gm&st=nueys5na&dl=1')
    known_hash = ('5d4728fb31d85e4126d0c7b096014ce5c03fe8b30eb26c969948965a'
                  'a189f668')
    fname = pooch.retrieve(
        url=file_url, known_hash=known_hash,
        fname='monkey_stim.csv', path=data_path
    )
    return fname


def get_zeta_example_data():
    """Fetch the MATLAB example dataset distributed with zetapy.

    Returns
    -------
    fname : str
        Path to the checksum-verified file in the local data directory.
    """
    import pooch

    data_path = get_data_path()
    github_url = 'https://github.com/JorritMontijn/zetapy/raw/master/zetapy/ExampleDataZetaTest.mat'


    known_hash = ('af93a1887e8afcdfe9a6d212dc6c928fede46d31b184d91288f4f862'
                  'dfddc59f')
    fname = pooch.retrieve(
        url=github_url, known_hash=known_hash,
        fname='zeta_example_data.mat', path=data_path
    )
    return fname


def get_test_data_link():
    """Return the download URL for the pylabianca test fixtures.

    Returns
    -------
    url : str
        Direct download link for the ZIP archive.
    """
    dropbox_lnk = ('https://www.dropbox.com/scl/fo/757tf3ujqga3sa2qocm4l/h?'
                   'rlkey=mlz44bcqtg4ds3gsc29b2k62x&dl=1')
    return dropbox_lnk


def download_test_data():
    """Download and unpack missing test fixtures into the local data directory.

    The archive is skipped when all required fixture files are present.
    """
    data_dir = get_data_path()
    check_files = [
        'ft_spk_epoched.mat', 'monkey_stim.csv',
        'p029_sort_final_01_events.mat',
        op.join('test_osort_data', 'sub-U04_switchorder',
                'CSCA130_mm_format.mat'),
        op.join('test_neuralynx', 'sub-U06_ses-screening_set-U6d_run-01_ieeg',
                'CSC129.ncs')
    ]

    if all([op.isfile(op.join(data_dir, f)) for f in check_files]):
        return

    import pooch
    import zipfile

    # set up paths
    fname = 'temp_file.zip'
    download_link = get_test_data_link()

    # download the file
    hash = None
    pooch.retrieve(url=download_link, known_hash=hash,
                   path=data_dir, fname=fname)

    # unzip and extract
    # TODO - optionally extract only the missing files
    destination = op.join(data_dir, fname)
    zip_ref = zipfile.ZipFile(destination, 'r')
    zip_ref.extractall(data_dir)
    zip_ref.close()

    # remove the zipfile
    os.remove(destination)

