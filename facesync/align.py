"""
Align recordings to a target soundtrack using several audio windows.

A single offset, estimated from the first few seconds, is wrong by the end of a
long recording if the camera's clock runs slightly fast or slow, and it cannot
describe a recording that the camera split into several files. Here each
recording is matched to the target in several short windows, and one model is
fit to all of them:

    target_time = start[file] + (1 + drift) * file_time

with one start per file and one drift per recording. Nothing is written to disk
and the videos are never re-encoded: use the returned times to look up frames.

Requires Python 3 and ffmpeg.
"""
__all__ = ['Alignment', 'Target', 'align_recording', 'align_recordings',
           'load_audio', 'get_duration']

import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq


def _run(cmd):
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError('%s failed: %s' % (
            cmd[0], proc.stderr.decode(errors='replace').strip()[-500:]))
    return proc.stdout


def get_duration(path):
    """Duration of a media file in seconds."""
    out = _run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                '-of', 'default=nw=1:nk=1', str(path)])
    return float(out)


def load_audio(path, rate=4000, start=0, duration=None):
    """Read mono audio from an audio or video file, without temporary files.

    Only the requested section is read, so this is quick even for large videos.

    Args:
        path: audio or video file
        rate: sampling rate to convert to, in Hz
        start: where to start reading, in seconds
        duration: seconds to read; None reads to the end

    Returns:
        1D float32 array
    """
    cmd = ['ffmpeg', '-v', 'error', '-ss', repr(float(start))]
    if duration is not None:
        cmd += ['-t', repr(float(duration))]
    cmd += ['-i', str(path), '-map', '0:a:0', '-vn', '-sn', '-dn',
            '-ac', '1', '-ar', str(int(rate)), '-f', 'f32le', '-']
    return np.frombuffer(_run(cmd), dtype='<f4')


class Target(object):
    """Target audio, transformed once so it can be reused for many recordings.

    Args:
        audio: audio or video file, or a 1D array already sampled at `rate`
        rate: sampling rate used for matching, in Hz
        max_window: longest window that will be matched, in seconds
        band: lowest and highest frequency to use, in Hz
    """

    def __init__(self, audio, rate=4000, max_window=60, band=(150, 1800)):
        x = audio if isinstance(audio, np.ndarray) else load_audio(audio, rate)
        if x.ndim != 1 or len(x) == 0:
            raise ValueError('Target audio must be a non-empty 1D signal')
        self.rate = int(rate)
        self.n = len(x)
        self.duration = self.n / float(self.rate)
        self.max_window = max_window
        # Room for windows that start before or end after the target
        self._size = next_fast_len(self.n + int(max_window * self.rate * 1.01) + 1, real=True)
        freq = rfftfreq(self._size, 1. / self.rate)
        self._band = (freq >= band[0]) & (freq <= band[1])
        if not self._band.any():
            raise ValueError('No frequencies left: check band and rate')
        self._fft = rfft(x - x.mean(), self._size)[self._band]

    def match(self, y):
        """Find where a clip falls in the target.

        Args:
            y: 1D clip sampled at `self.rate`

        Returns:
            time: target time of the start of the clip, in seconds. Negative if
                the clip starts before the target does.
            quality: height of the best match relative to the next best one
                more than 50 ms away. Unrelated audio gives values close to 1.
        """
        if len(y) > self.max_window * self.rate * 1.01:
            raise ValueError('Clip is longer than max_window')
        y = np.asarray(y, dtype=float)
        if len(y) < 2 or np.ptp(y) == 0:
            return np.nan, 0.
        cross = self._fft * np.conj(rfft(y - y.mean(), self._size)[self._band])
        # Whitening gives every frequency the same say. This sharpens the peak
        # and makes it robust to echo, loudness and the camera's microphone.
        mag = np.abs(cross)
        spec = np.zeros(self._size // 2 + 1, dtype=complex)
        spec[self._band] = cross / (mag + 1e-3 * mag.max() + 1e-300)
        corr = irfft(spec, self._size)

        k = int(np.argmax(corr))
        near = int(.05 * self.rate)
        others = corr.copy()
        others[np.arange(k - near, k + near + 1) % self._size] = 0
        second = others.max()
        quality = float(corr[k] / second) if second > 0 else 0.
        # Fit a parabola through the peak to get below one sample
        a, b, c = corr[k - 1], corr[k], corr[(k + 1) % self._size]
        curve = a - 2 * b + c
        shift = .5 * (a - c) / curve if curve < 0 else 0.
        if k >= self.n:  # wrapped around: starts before the target
            k -= self._size
        return (k + shift) / self.rate, quality


class Alignment(object):
    """Result of aligning one recording. See `align_recording`.

    Attributes:
        files: files that make up the recording, in order
        durations: duration of each file, in seconds
        starts: target time at which each file starts, in seconds; nan if that
            file could not be matched
        drift: clock drift. 1e-4 means the target advances 0.1 ms more than the
            recording every second.
        windows: list of dicts with every window tried: file (index), time
            (centre, in file time), target_time, quality, used, residual
        joins: gap (positive) or overlap (negative) between consecutive files,
            in seconds
        max_residual: largest leftover error over the windows used, in seconds
        coverage: fraction of the target that was recorded, from 0 to 1, counting
            only files that could be matched
        ok: True if no problem was found
        problems: list of strings saying what to check
    """

    def __init__(self, files, durations, starts, drift, windows, joins,
                 max_residual, coverage, problems):
        self.files = files
        self.durations = durations
        self.starts = starts
        self.drift = drift
        self.windows = windows
        self.joins = joins
        self.max_residual = max_residual
        self.coverage = coverage
        self.problems = problems

    @property
    def ok(self):
        return not self.problems

    @property
    def offset(self):
        """Time in the first file at which the target starts, in seconds.

        This is the offset used by `facesync.offsets` and `trim_vids`.
        """
        return -self.starts[0] / (1 + self.drift)

    def to_target_time(self, time, file=0):
        """Convert times in one of the files to target times."""
        return self.starts[file] + (1 + self.drift) * np.asarray(time, dtype=float)

    def to_file_time(self, target_time):
        """Find the file and the time in it for each target time.

        Args:
            target_time: array of target times, in seconds

        Returns:
            file: index of the file, or -1 where the target was not recorded
            time: time in that file, in seconds, or nan
        """
        target_time = np.atleast_1d(np.asarray(target_time, dtype=float))
        file = np.full(target_time.shape, -1, dtype=int)
        time = np.full(target_time.shape, np.nan)
        for i, (start, duration) in enumerate(zip(self.starts, self.durations)):
            if np.isnan(start):
                continue
            t = (target_time - start) / (1 + self.drift)
            inside = (t >= 0) & (t < duration) & (file == -1)
            file[inside] = i
            time[inside] = t[inside]
        return file, time

    def __repr__(self):
        if np.isnan(self.starts).all():
            return '<Alignment: no match>'
        return '<Alignment: %s, offset %.3f s, drift %.1f ppm, %d/%d windows, max residual %.1f ms, covers %.0f%%>' % (
            'ok' if self.ok else 'CHECK: ' + '; '.join(self.problems), self.offset,
            self.drift * 1e6, sum(w['used'] for w in self.windows),
            len(self.windows), self.max_residual * 1e3, 100 * self.coverage)


def _consensus(time, target, max_drift, tol=1.):
    """Largest set of windows that agree on one start and a plausible drift.

    `time` treats the files as if they were joined without gaps, so `tol` has to
    allow for real gaps between files. A line is tried through every pair.
    """
    shift = target - time
    lines = [(s, 0.) for s in shift]
    for i, j in combinations(range(len(time)), 2):
        if abs(time[i] - time[j]) > 1:
            slope = (shift[i] - shift[j]) / (time[i] - time[j])
            if abs(slope) <= max_drift:
                lines.append((shift[i] - slope * time[i], slope))
    best, best_score = np.zeros(len(time), dtype=bool), (0, 0)
    for start, slope in lines:
        error = np.abs(shift - start - slope * time)
        inside = error <= tol
        score = (inside.sum(), -error[inside].sum())
        if score > best_score:
            best, best_score = inside, score
    return best


def _fit(file, time, target, max_drift):
    """Least squares fit of one start per file and one drift."""
    files = np.unique(file)
    design = (file[:, None] == files).astype(float)
    # Drift is only measurable if some file has windows that are far apart
    span = max(np.ptp(time[file == f]) for f in files)
    drift = 0.
    if len(time) >= len(files) + 2 and span >= 60:
        X = np.column_stack([design, time])
        drift = np.linalg.lstsq(X, target - time, rcond=None)[0][-1]
        drift = float(np.clip(drift, -max_drift, max_drift))
    starts = dict((int(f), float(np.mean((target - (1 + drift) * time)[file == f])))
                  for f in files)
    residual = target - (1 + drift) * time - np.array([starts[int(f)] for f in file])
    return starts, drift, residual


def _coverage(starts, durations, drift, target_duration):
    """Fraction of the target inside at least one matched file."""
    covered, last = 0., 0.
    for start, duration in sorted(zip(starts, durations)):
        end = min(start + (1 + drift) * duration, target_duration)
        covered += max(0., end - max(start, last))
        last = max(last, end)
    return covered / target_duration


def _match_centre(clip, target, drift=0.):
    """Target time of the centre of a clip, after correcting it for drift."""
    if drift and len(clip) > 1:
        n = int(len(clip) * (1 + drift))
        clip = np.interp(np.arange(n) / (1 + drift), np.arange(len(clip)), clip)
    found, quality = target.match(clip)
    return found + len(clip) / 2. / target.rate, quality


def _select(windows, joined, min_quality, max_drift):
    """Windows that match well and agree with each other, and the fit to them."""
    good = [w for w in windows if w['quality'] >= min_quality]
    if good:
        keep = _consensus(np.array([joined[w['file']] + w['time'] for w in good]),
                          np.array([w['target_time'] for w in good]), max_drift)
        good = [w for w, k in zip(good, keep) if k]
    if not good:
        return [], None
    return good, _fit(*[np.array([w[k] for w in good])
                        for k in ('file', 'time', 'target_time')], max_drift=max_drift)


def align_recording(files, target, n_windows=5, window=25, min_quality=1.3,
                    max_drift=2e-3, tolerance=.1, min_coverage=.99):
    """Align one recording to the target.

    Args:
        files: a file, or a list of files if the camera split the recording, in
            the order they were recorded
        target: `Target`, or an audio or video file. Pass a `Target` when
            aligning several recordings, so it is only processed once.
        n_windows: windows to match in each file, spread from start to end
        window: length of each window, in seconds
        min_quality: windows with a lower match quality are ignored
        max_drift: largest plausible drift, as a fraction (2e-3 is 0.2%)
        tolerance: largest leftover error that is acceptable, in seconds
        min_coverage: smallest fraction of the target that should have been
            recorded. Use 0 if recordings are meant to cover only part of it.

    Returns:
        `Alignment`. Check `ok` and `problems` before using it.
    """
    if isinstance(files, (str, bytes)) or not hasattr(files, '__iter__'):
        files = [files]
    files = list(files)
    if not files:
        raise ValueError('No files to align')
    if not isinstance(target, Target):
        target = Target(target, max_window=max(window, 60))
    durations = [get_duration(f) for f in files]
    joined = np.concatenate([[0], np.cumsum(durations)[:-1]])

    windows, clips = [], []
    for i, (path, duration) in enumerate(zip(files, durations)):
        length = min(window, duration)
        starts = np.unique(np.linspace(0, duration - length, n_windows))
        for start in starts:
            clip = load_audio(path, target.rate, start, length)
            found, quality = _match_centre(clip, target)
            clips.append(clip)
            windows.append(dict(file=i, time=start + len(clip) / 2. / target.rate,
                                target_time=found, quality=quality, used=False,
                                residual=np.nan))

    good, fit = _select(windows, joined, min_quality, max_drift)
    # A drifting clock slides against the target within a window, which blurs the
    # match. If that is noticeable, correct the clips for it and match again.
    if good and abs(fit[1]) * window > 2e-3:
        for w, clip in zip(windows, clips):
            w['target_time'], w['quality'] = _match_centre(clip, target, fit[1])
        good, fit = _select(windows, joined, min_quality, max_drift)
    starts = np.full(len(files), np.nan)
    if not good:
        return Alignment(files, durations, starts, np.nan, windows, [], np.nan, 0.,
                         ['no part of the recording matches the target'])

    fitted, drift, residual = fit
    for w, r in zip(good, residual):
        w['used'], w['residual'] = True, float(r)
    for f, s in fitted.items():
        starts[f] = s
    joins = [float(starts[i + 1] - starts[i] - (1 + drift) * durations[i])
             for i in range(len(files) - 1)]
    max_residual = float(np.abs(residual).max())

    problems = []
    if len(good) < 3:
        problems.append('only %d usable window(s)' % len(good))
    # Windows that overlap say little more than one window
    centres = [w['target_time'] for w in good]
    if max(centres) - min(centres) < 2 * window:
        problems.append('usable windows are only %.0f s apart' % (max(centres) - min(centres)))
    # A file recorded entirely before or after the target has nothing to match
    end = (1 + drift) * (joined + durations) + np.nanmedian(starts - (1 + drift) * joined)
    begin = end - (1 + drift) * np.array(durations)
    for i in np.flatnonzero(np.isnan(starts)):
        if end[i] > window and begin[i] < target.duration - window:
            problems.append('file %d does not match' % i)
    if max_residual > tolerance:
        problems.append('windows disagree by up to %.3f s' % max_residual)
    known = [j for j in joins if not np.isnan(j)]
    if any(abs(j) > tolerance for j in known):
        problems.append('gap or overlap of %.3f s between files' % max(known, key=abs))
    if abs(drift) >= max_drift:
        problems.append('drift is at its limit')
    matched = ~np.isnan(starts)
    coverage = _coverage(starts[matched], np.array(durations)[matched], drift, target.duration)
    if coverage < min_coverage:
        problems.append('covers only %.1f%% of the target, %.0f s missing' % (
            100 * coverage, (1 - coverage) * target.duration))
    return Alignment(files, durations, starts, drift, windows, joins,
                     max_residual, coverage, problems)


def align_recordings(recordings, target, n_jobs=1, **kwargs):
    """Align several recordings to the same target.

    Args:
        recordings: list with one entry per recording: a file, or a list of
            files if the camera split it
        target: `Target`, or an audio or video file
        n_jobs: recordings to process at once. More is not always faster if the
            files are on a spinning disk.
        **kwargs: passed to `align_recording`

    Returns:
        list of `Alignment`, in the same order
    """
    if not isinstance(target, Target):
        target = Target(target, max_window=max(kwargs.get('window', 25), 60))
    with ThreadPoolExecutor(n_jobs) as pool:
        return list(pool.map(lambda r: align_recording(r, target, **kwargs), recordings))
