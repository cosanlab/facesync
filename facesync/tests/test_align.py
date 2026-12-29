import os

import numpy as np
import pytest
import scipy.io.wavfile as wav
from scipy.signal import butter, sosfilt

from facesync.align import Target, align_recording, align_recordings, load_audio
from facesync.facesync import facesync

RATE = 8000
RESOURCES = os.path.join(os.path.dirname(__file__), 'resources')


def save(path, x):
    wav.write(str(path), RATE, (x / np.abs(x).max() * 30000).astype(np.int16))
    return str(path)


@pytest.fixture(scope='module')
def show():
    """Ten minutes of noise bursts that vary in loudness, like a soundtrack."""
    rng = np.random.RandomState(0)
    n = 600 * RATE
    loudness = np.repeat(rng.gamma(.6, 1, n // 1600), 1600)
    sos = butter(2, [200, 2500], 'band', fs=RATE, output='sos')
    return sosfilt(sos, rng.randn(n)) * loudness


@pytest.fixture(scope='module')
def target(show, tmp_path_factory):
    return Target(save(tmp_path_factory.mktemp('target') / 'show.wav', show))


def record(show, offset, seconds, drift=0., snr=5., seed=1):
    """What a camera started `offset` s before the show would hear in the room."""
    t = np.arange(int(seconds * RATE)) / float(RATE)
    y = np.interp((t - offset) * (1 + drift), np.arange(len(show)) / float(RATE),
                  show, left=0, right=0)
    y = y + .5 * np.roll(y, 104) + .3 * np.roll(y, 296)  # echoes
    return y / y.std() + 10 ** (-snr / 20) * np.random.RandomState(seed).randn(len(y))


@pytest.mark.parametrize('offset', [6.2, 45., -30.])
@pytest.mark.parametrize('drift', [0., 1e-4, -1.3e-3])
def test_offset_and_drift(show, target, tmp_path, offset, drift):
    f = save(tmp_path / 'cam.wav', record(show, offset, 500, drift))
    a = align_recording(f, target, min_coverage=0)
    assert a.ok, a.problems
    assert abs(a.offset - offset) < .01
    assert abs(a.drift - drift) < 2e-5
    t = np.array([100., 490.])
    np.testing.assert_allclose(a.to_target_time(t), (t - offset) * (1 + drift), atol=.01)


def test_noise_at_start(show, target, tmp_path):
    y = record(show, 6.2, 500)
    y[4 * RATE:4 * RATE + 800] += 60 * np.random.RandomState(2).randn(800)
    a = align_recording(save(tmp_path / 'cam.wav', y), target, min_coverage=0)
    assert a.ok, a.problems
    assert abs(a.offset - 6.2) < .01


def split(show, tmp_path, gap):
    y = record(show, 12., 580, 1e-4)
    cut, skip = 280 * RATE, int(gap * RATE)
    return [save(tmp_path / 'one.wav', y[:cut]), save(tmp_path / 'two.wav', y[cut + skip:])]


def test_split_recording(show, target, tmp_path):
    a = align_recording(split(show, tmp_path, .04), target, min_coverage=0)
    assert a.ok, a.problems
    assert abs(a.joins[0] - .04) < .01
    file, time = a.to_file_time([0., 100., 400., 599.])
    assert list(file) == [0, 0, 1, -1]
    assert np.isnan(time[-1])
    for f, t, expected in zip(file, time, [0., 100., 400.]):
        assert abs(a.to_target_time(t, f) - expected) < 1e-6


def test_missing_section_is_reported(show, target, tmp_path):
    a = align_recording(split(show, tmp_path, .5), target)
    assert not a.ok
    assert abs(a.joins[0] - .5) < .01
    assert 'gap' in a.problems[0]


def test_file_after_the_show_is_not_a_problem(show, target, tmp_path):
    f = save(tmp_path / 'cam.wav', record(show, 5., 590))
    extra = save(tmp_path / 'after.wav', np.random.RandomState(3).randn(120 * RATE))
    a = align_recording([f, extra], target, min_coverage=0)
    assert np.isnan(a.starts[1])
    assert a.ok, a.problems


def test_coverage(show, target, tmp_path):
    a = align_recording(save(tmp_path / 'all.wav', record(show, 5., 610)), target)
    assert a.ok, a.problems
    assert abs(a.coverage - 1) < 1e-3
    a = align_recording(save(tmp_path / 'early.wav', record(show, 5., 555)), target)
    assert a.problems == ['covers only 91.7% of the target, 50 s missing']
    # Starts 30 s late and stops at 370 s; two files must not be counted twice
    y = record(show, -30., 340)
    parts = [save(tmp_path / 'one.wav', y[:200 * RATE]), save(tmp_path / 'two.wav', y[200 * RATE:])]
    assert abs(align_recording(parts, target).coverage - 340 / 600.) < 1e-3


def test_short_clip_is_flagged(show, target, tmp_path):
    a = align_recording(save(tmp_path / 'cam.wav', record(show, -100., 32)), target, min_coverage=0)
    assert abs(a.offset + 100) < .01
    assert not a.ok and 'apart' in a.problems[0]


def test_unmatched_file_does_not_hide_a_gap(show, target, tmp_path):
    y = record(show, 5., 590)
    files = [save(tmp_path / 'one.wav', y[:180 * RATE]),
             save(tmp_path / 'two.wav', y[int(180.5 * RATE):360 * RATE]),
             save(tmp_path / 'other.wav', np.random.RandomState(4).randn(120 * RATE))]
    a = align_recording(files, target)
    assert np.isnan(a.joins[1])
    assert 'file 2 does not match' in a.problems
    assert 'gap or overlap of 0.500 s between files' in a.problems


def test_unrelated_audio_does_not_match(target, tmp_path):
    for seed in range(5):
        y = np.random.RandomState(seed + 10).randn(300 * RATE)
        a = align_recording(save(tmp_path / 'cam.wav', y), target)
        assert not a.ok


def test_silence_does_not_match(target, tmp_path):
    f = str(tmp_path / 'cam.wav')
    wav.write(f, RATE, np.zeros(100 * RATE, dtype=np.int16))
    assert not align_recording(f, target).ok


def test_facesync_method_writes_nothing(show, target, tmp_path):
    files = [save(tmp_path / ('%d.wav' % i), record(show, o, 400, seed=i))
             for i, o in enumerate([3., 20.])]
    before = sorted(os.listdir(str(tmp_path)))
    fs = facesync(video_files=files, target_audio=target)
    out = fs.find_offset_windows(n_jobs=2)
    assert len(out) == 2
    np.testing.assert_allclose(fs.offsets, [3., 20.], atol=.01)
    assert sorted(os.listdir(str(tmp_path))) == before


def test_order_is_kept(show, target, tmp_path):
    files = [save(tmp_path / ('%d.wav' % i), record(show, o, 300, seed=i))
             for i, o in enumerate([9., 1., 5.])]
    out = align_recordings(files, target, n_jobs=3)
    np.testing.assert_allclose([a.offset for a in out], [9., 1., 5.], atol=.01)


def test_real_recording():
    """Short GoPro clip: agrees with the offset from the existing methods."""
    clip = load_audio(os.path.join(RESOURCES, 'sample1.MP4'), 4000)
    tune = Target(clip)
    found, quality = tune.match(load_audio(os.path.join(RESOURCES, 'cosan_synctune.wav'), 4000))
    assert abs(found - 15.161) < .01
    assert quality > 1.3
