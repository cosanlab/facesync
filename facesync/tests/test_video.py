import os
import shutil
import subprocess

import numpy as np
import pytest
import scipy.io.wavfile as wav

from facesync.facesync import facesync, _get_vid_resolution

RESOURCES = os.path.join(os.path.dirname(__file__), 'resources')


def ffmpeg(*args):
    subprocess.check_call(['ffmpeg', '-v', 'error', '-y'] + list(args))


def duration(path):
    return float(subprocess.check_output(
        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
         '-of', 'default=nw=1:nk=1', path]).decode())


def brightness(path, time):
    """Mean brightness of the frame at a given time."""
    out = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', path, '-ss', str(time),
                                   '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'])
    return np.frombuffer(out, dtype=np.uint8).mean()


@pytest.fixture
def folder(tmpdir):
    # Paths with spaces are common, e.g. on external drives
    return str(tmpdir.mkdir('my videos'))


def make_video(folder, name, color='black', size='64x36'):
    path = os.path.join(folder, name)
    ffmpeg('-f', 'lavfi', '-i', 'color=%s:s=%s:r=30:d=2' % (color, size),
           '-f', 'lavfi', '-i', 'sine=d=2', '-pix_fmt', 'yuv420p', path)
    return path


def test_resolution():
    assert _get_vid_resolution(os.path.join(RESOURCES, 'sample1.MP4')) == (64, 36)


def test_resize(folder):
    vid = os.path.join(folder, 'sample1.MP4')
    shutil.copy(os.path.join(RESOURCES, 'sample1.MP4'), vid)
    fs = facesync(video_files=[vid])
    # 32 would give an odd width, 57, which h264 does not allow
    assert fs.resize_vids(resolution=32) == [os.path.join(folder, 'sample1_32.MP4')]
    width, height = _get_vid_resolution(os.path.join(folder, 'sample1_32.MP4'))
    assert height == 32 and width % 2 == 0
    assert abs(duration(os.path.join(folder, 'sample1_32.MP4')) - duration(vid)) < .1
    assert fs.resize_vids(resolution=36) == [vid]


def test_failed_resize_raises_and_leaves_no_file(folder):
    vid = make_video(folder, 'a.mp4')
    with pytest.raises(RuntimeError):
        facesync(video_files=[vid]).resize_vids(resolution=100001)
    assert os.listdir(folder) == ['a.mp4']


def test_concat(folder):
    vids = [make_video(folder, 'a.mp4', 'black'), make_video(folder, 'b.mp4', 'white')]
    # Left over from another run: must be neither used nor deleted
    leftover = os.path.join(folder, 'intermediate0.ts')
    open(leftover, 'w').close()
    facesync(video_files=vids).concat_vids()
    out = os.path.join(folder, 'a_all.mp4')
    assert abs(duration(out) - 4) < .15
    assert brightness(out, 1) < 50 and brightness(out, 3) > 200
    assert sorted(os.listdir(folder)) == ['a.mp4', 'a_all.mp4', 'b.mp4', 'intermediate0.ts']


def test_concat_different_resolutions(folder):
    vids = [make_video(folder, 'a.mp4'), make_video(folder, 'b.mp4', size='128x72')]
    with pytest.raises(TypeError):
        facesync(video_files=vids).concat_vids()
    out = os.path.join(folder, 'joined.mp4')
    facesync(video_files=vids).concat_vids(final_vidname=out, resolution_fix=True)
    assert _get_vid_resolution(out) == (64, 36)
    assert abs(duration(out) - 4) < .15


def test_failed_concat_raises_and_cleans_up(folder):
    good, bad = make_video(folder, 'a.mp4'), os.path.join(folder, 'b.mp4')
    open(bad, 'w').close()
    with pytest.raises(RuntimeError):
        facesync(video_files=[good, bad]).concat_vids(checkres=False)
    assert sorted(os.listdir(folder)) == ['a.mp4', 'b.mp4']


def test_distance_does_not_overflow(folder):
    rate, rng = 4000, np.random.RandomState(0)
    # Smoothed noise, so that a search step close to the true offset still matches
    show = np.convolve(rng.randn(12 * rate), np.hanning(200), 'same')
    show = np.clip(show / show.std() * 9000, -32000, 32000)
    target, sample = os.path.join(folder, 'target.wav'), os.path.join(folder, 'sample.wav')
    wav.write(target, rate, show[3 * rate:8 * rate].astype(np.int16))
    # Quieter, with some noise, like a recording made in the room
    wav.write(sample, rate, (.6 * show + rng.randn(len(show)) * 1000).astype(np.int16))
    fs = facesync(audio_files=[sample], target_audio=target)
    ds = fs.find_offset_dist(length=2, search_start=0, search_end=6, fps=100)
    assert abs(fs.offsets[0] - 3) < .011
    assert min(ds[0]) >= 0


def test_extract_audio(folder):
    vid = make_video(folder, 'a.mp4')
    fs = facesync(video_files=[vid])
    fs.extract_audio(rate=8000)
    assert fs.audio_files == [os.path.join(folder, 'a.wav')]
    rate, data = wav.read(fs.audio_files[0])
    assert rate == 8000 and abs(len(data) / 8000. - 2) < .1


def test_trim(folder):
    joined = os.path.join(folder, 'joined.mp4')
    facesync(video_files=[make_video(folder, 'a.mp4', 'black'),
                          make_video(folder, 'b.mp4', 'white')]).concat_vids(final_vidname=joined)
    assert brightness(joined, .5) < 50
    facesync(video_files=[joined]).trim_vids(offsets=[2.5])
    out = os.path.join(folder, 'joined_trimmed.mp4')
    assert abs(duration(out) - 1.5) < .15
    assert brightness(out, .5) > 200


def test_failure_raises_and_keeps_older_output(folder):
    vid = os.path.join(folder, 'broken.mp4')
    open(vid, 'w').close()
    for name in ['broken.wav', 'broken_trimmed.mp4']:
        with open(os.path.join(folder, name), 'w') as f:
            f.write('older result')
    before = sorted(os.listdir(folder))
    fs = facesync(video_files=[vid])
    with pytest.raises(RuntimeError):
        fs.extract_audio()
    with pytest.raises(RuntimeError):
        fs.trim_vids(offsets=[1.])
    assert sorted(os.listdir(folder)) == before
    for name in ['broken.wav', 'broken_trimmed.mp4']:
        with open(os.path.join(folder, name)) as f:
            assert f.read() == 'older result'


def test_input_is_never_overwritten(folder):
    path = os.path.join(folder, 'a.wav')
    wav.write(path, 8000, np.zeros(8000, dtype=np.int16))
    with pytest.raises(ValueError):
        facesync(video_files=[path]).extract_audio()
    assert len(wav.read(path)[1]) == 8000
