"""CPU reference for the two semicoherent J2145 searches.

Each row contains one detector's data on a barycentric clock. Sort by
segment midpoint. Equal midpoints force the same frequency in both sites.
These routines use NumPy and retain the FFT grid in memory. For a full
search, process one segment or one orbit at a time.
"""
import numpy as np

from .orbit import bsb_delay


def max_drop(seconds, bin_hz, spin_down=1e-11):
    """Round the allowed frequency decrease to the nearest bin, ties up."""
    if bin_hz <= 0 or spin_down < 0 or np.any(np.asarray(seconds) < 0):
        raise ValueError("invalid frequency spacing, spin-down or time order")
    return np.floor(np.asarray(seconds) * spin_down / bin_hz + 0.5).astype(int)


def track(power, drops, endpoint=None):
    """Maximize summed power for each endpoint, or trace one chosen path.

    A row may follow its own bin or any of the next 'drop' higher bins.
    The edges do not wrap. Ties prefer the smallest frequency change.
    """
    power = np.asarray(power)
    if power.ndim != 2 or not power.size or not np.isfinite(power).all():
        raise ValueError("expected finite segment by frequency scores")
    drops = np.asarray(drops)
    if (drops.shape != (len(power) - 1,) or np.any(drops < 0)
            or not np.all(drops == drops.astype(int))):
        raise ValueError("need a nonnegative integer for each gap")
    score = power[0].astype(float)
    parents = []
    bins = np.arange(len(score))
    for row, drop in zip(power[1:], drops.astype(int)):
        width = min(drop + 1, len(score))
        padded = np.pad(score, (0, width - 1), constant_values=-np.inf)
        choices = np.lib.stride_tricks.sliding_window_view(padded, width)
        if endpoint is None:
            score = row + choices.max(axis=1)
        else:
            parents.append(bins + choices.argmax(axis=1))
            score = row + score[parents[-1]]
    if endpoint is None:
        return score
    if not 0 <= endpoint < len(score):
        raise ValueError("endpoint outside the frequency grid")
    path = [endpoint]
    for parent in reversed(parents):
        path.append(parent[path[-1]])
    return np.array(path[::-1]), score[endpoint]


def source_series(data, start, dt, theta, f_ref):
    """Remove the binary carrier and interpolate onto uniform emission time."""
    t = start + dt * np.arange(len(data))
    delay = bsb_delay(t, *theta, fixed_iters=5)
    mixed = data * np.exp(-2j * np.pi * f_ref * delay)
    u = t + delay[0]
    arrival = u
    for _ in range(2):
        arrival = u - bsb_delay(arrival, *theta, fixed_iters=5)
    # Four-point Keys cubic convolution, replicating the segment edges.
    pos = (arrival - start) / dt
    j = np.floor(pos).astype(int)
    s = pos - j
    a, b, c, d = (mixed[np.clip(j + k, 0, len(t) - 1)] for k in (-1, 0, 1, 2))
    return b + 0.5 * s * (c - a + s * (2*a - 5*b + 4*c - d + s * (3*(b-c) + d-a)))


def background(power, width=1001):
    """Mean exponential power from disjoint medians, interpolated in log power."""
    n = len(power) // width
    if not n:
        raise ValueError("shorter than one background window")
    m = np.median(power[:n*width].reshape(n, width), axis=1) / np.log(2)
    if m.max() <= 0:
        raise ValueError("zero background")
    centers = (np.arange(n) + 0.5) * width
    logm = np.log(np.maximum(m, m.max() * 1e-12))
    return np.exp(np.interp(np.arange(len(power)), centers, logm))


def segment_power(data, live, start, dt, theta, f_ref, antenna=None):
    """Zero-padded FFT power per live sample or sum over fitted antenna modes.

    Masked samples are zero. With antenna=None the ratio to a background
    computed in the first orbit cancels the original segment noise scale.
    Otherwise pass the two real antenna responses as columns in detector
    time, evaluated at the barycentric sample times.
    """
    live = np.asarray(live, bool)
    if live.shape != np.shape(data) or not live.any():
        raise ValueError("missing live samples")
    data = np.where(live, data, 0)

    def spectrum(x):
        y = source_series(x, start, dt, theta, f_ref)
        return abs(np.fft.fftshift(np.fft.fft(y, 2*len(y))))**2

    if antenna is None:
        return spectrum(data) / live.sum()
    response = np.asarray(antenna, float)
    if response.shape != (len(data), 2):
        raise ValueError("expected two antenna columns")
    gram = response[live].T @ response[live]
    eigen, axes = np.linalg.eigh(gram)
    keep = eigen > eigen[-1] * 1e-10
    if not keep.any():
        raise ValueError("unmeasured polarization")
    modes = response @ (axes[:, keep] / np.sqrt(eigen[keep]))
    return sum(spectrum(data * mode) for mode in modes.T), int(keep.sum())


def profile(orbits, weights, drops):
    """O4a+b log sum over orbit masses, after maximizing each track.

    Supply an iterable of background-divided powers (noise mean one)
    with one segment-by-frequency array per orbit.
    """
    total = -np.inf
    for power, weight in zip(orbits, weights, strict=True):
        if weight <= 0:
            raise ValueError("nonpositive template weight")
        total = np.logaddexp(total, np.log(weight) + track(power, drops))
    return total


def antenna_score(power, noise, rank, response, drops):
    """All-O4 profile for one orbit. Normalize at the terminal frequency."""
    weight = np.asarray(response)[:, None] / noise
    rank = np.asarray(rank)[:, None]
    excess = (power / noise - rank) / np.sqrt(rank)
    return track(weight * excess, drops) / np.sqrt((weight**2).sum(axis=0))


def baseband_signal(t, antenna, theta, f_ref, epoch, frequency, fdot, h0, cosi, psi, phi0):
    """Continuous wave in sky-corrected data, with the binary delay still present.

    Supply the two zero-polarization responses at the corresponding detector
    times. Frequencies are in Hz, angular arguments in radians. phi0 is the
    rotational phase for a signal at twice the stellar rotation frequency.
    """
    t = np.asarray(t, dtype=float)
    a, b = np.asarray(antenna, dtype=float).T
    c, s = np.cos(2*psi), np.sin(2*psi)
    plus, cross = a*c+b*s, b*c-a*s
    amplitude = h0/2 * ((1+cosi**2)/2 * plus - 1j*cosi*cross)
    delay = bsb_delay(t, *theta)
    elapsed = t + delay - epoch
    cycles = (frequency-f_ref)*elapsed + .5*fdot*elapsed**2 + f_ref*delay
    return amplitude * np.exp(2j*(phi0 + np.pi*cycles))
