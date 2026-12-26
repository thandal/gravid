"""Reconstruct the search prior and compare the actual bank to later orbits."""
import numpy as np
from scipy.spatial import cKDTree

from gravid.orbit import kepler_solve
from gravid.orbital_metric import window_metric
from gravid.posterior import OrbitalPosterior, nodes_metric
from . import AB, ORBIT, SEGMENT, read, rows

AU_SECONDS = 499.00478384
LB = 1.550519768e-8
DAY = 86400


def search_orbit():
    """Propagate the independent published errors, including the mass ratio."""
    src = read(ORBIT / "orbit_2024.json")
    p = src["parameters"]
    pb, dp = p["Orbital period"]
    a, da = p["Semi-major axis"]
    star, ds = p["Luminous star mass"]
    dark, dd = p["Neutron star mass"]
    inc, di = np.radians(p["Inclination"])
    e, de = p["Eccentricity"]
    omega, dw = p["Argument of periastron"]
    epoch, dt = p["Periastron time"]
    ratio = star / (star + dark)
    dr = np.hypot(dark * ds, star * dd) / (star + dark)**2
    x = a * ratio * np.sin(inc) * AU_SECONDS
    dx = x * np.linalg.norm([da/a, dr/ratio, di/np.tan(inc)])
    t0 = 57388.5 + epoch
    t0 -= LB * (t0 - 43144.0003725)
    period = pb * (1 - LB)
    w = np.radians((omega + 180) % 360)
    mean = np.array([period * DAY, x * (1-LB), e, w, (t0-44244) * DAY])
    sigma = np.array([dp * DAY * (1-LB), dx * (1-LB), de, np.radians(dw), dt * DAY])
    return OrbitalPosterior(mean, np.diag(sigma**2))


def velocity_check(theta):
    src = read(ORBIT / "orbit_2024.json")
    p = src["parameters"]
    pb, _, e, w, t0 = theta
    jd, velocity, _ = np.array(src["rv_jd_kms_sigma"]).T
    E = kepler_solve(2*np.pi*((jd - 2444244.5)*DAY - t0)/pb, e)
    anomaly = np.arctan2(np.sqrt(1-e*e)*np.sin(E), np.cos(E)-e)
    delta = velocity - p["Center-of-mass RV"][0]
    offset = p["RV semi-amplitude"][0] * (np.cos(anomaly + w) + e*np.cos(w))
    # The measured velocities belong to the luminous star, on the opposite side.
    return [float(np.sqrt(np.mean((delta + sign*offset)**2))) for sign in (1, -1)]


def dr4():
    """Same astrometry for the three mass priors, independent stellar masses."""
    order = ("ra dec parallax pmra pmdec semi_major_axis arg_periastron "
             "pos_ascending_node inclination eccentricity period t_periastron").split()
    row, = [r for r in rows(ORBIT / "gaia_dr4.csv") if r["solution_type"] == "Orbital"]
    mean = [float(row[k]) for k in order]
    sigma = [float(row[k + "_error"]) for k in order]
    lower = np.zeros((len(order), len(order)))
    lower[np.tril_indices(len(order), -1)] = np.fromstring(
        row["correlations"].strip("() "), sep=",")
    cov = (np.eye(len(order)) + lower + lower.T) * np.outer(sigma, sigma)
    rng = np.random.default_rng(20261216)
    n = 20000
    draw = rng.multivariate_normal(mean, cov, n, check_valid="raise").T
    a, w, _, inc, ecc, period, dt = draw[5:]
    a1 = a / draw[2]
    mass_function = a1**3 / (period / 365.25)**2
    t0 = 57936.375 + dt - 19.75/DAY - period  # previous periastron
    result = {}
    for mass, width in ((0.95, .05), (.865, .021), (1.027, .05)):
        star = rng.normal(mass, width, n)
        dark = np.full(n, 1.4)
        for _ in range(8):
            f = dark**3 / (star + dark)**2
            dark -= (f - mass_function) / (f * (3/dark - 2/(star+dark)))
        np.testing.assert_allclose(dark**3 / (star+dark)**2, mass_function)
        x = a1 * (star/dark) * np.sin(np.radians(inc)) * AU_SECONDS
        result[f"DR4_{mass:.3f}"] = np.column_stack(
            [period*DAY, x, ecc, np.radians((w+180) % 360), (t0-44244)*DAY])
    return result


def bank(prior, window, f_ref):
    """Placement windows absorb the final remainder. FFT segments drop it."""
    start, end = window
    edges = start + SEGMENT * np.arange(int((end-start)//SEGMENT) + 1)
    edges[-1] = end
    metric = np.mean([window_metric(prior.mean, prior.cov, f_ref + 32, a, b, n=256)
                      for a, b in zip(edges, edges[1:])], axis=0)
    return nodes_metric(prior, metric, mu_max=.2)


def geometry():
    prior = search_orbit()
    sigma = np.sqrt(np.diag(prior.cov))
    with np.load(ORBIT / "draws_2026.npz") as source:
        samples = {"2026": source["samples"], **dr4()}
    checks = read(ORBIT / "verification_2026.json")
    maximum = 0
    for anchor in checks["anchors"]:
        published = np.array(anchor["published_p16_p50_p84"])
        width = (published[2] - published[0]) / 2
        maximum = max(maximum, max(abs(anchor["reconstructed_p16_p50_p84"] - published)) / width)
    coverage = []
    with np.load(ORBIT / "templates.npz") as archive:
        for t in read(AB / "tiles.json"):
            i = t["tile"]
            rebuilt, weights, info = bank(prior, t["window_gps"], t["f_ref"])
            nodes = archive[f"nodes_{i}"]
            np.testing.assert_allclose(nodes, rebuilt, rtol=1e-9, atol=0)
            np.testing.assert_allclose(archive[f"weights_{i}"], weights, rtol=1e-10, atol=0)
            transform = info["eigvecs"] * np.sqrt(info["eigvals"])
            tree = cKDTree(((nodes - prior.mean) / sigma) @ transform)
            row = {"templates": len(nodes)}
            for name, draws in samples.items():
                coords = (draws - prior.mean) / sigma
                distance, _ = tree.query(coords @ transform)
                row[name] = int(np.sum(distance**2 <= .2))
                if name == "2026":
                    row["outside"] = int(np.any(abs(coords @ info["eigvecs"]) > 3, axis=1).sum())
            coverage.append(row)
    return dict(mean=prior.mean.tolist(), sigma=sigma.tolist(),
                rms_km_s=velocity_check(prior.mean), anchor_error=maximum,
                mean_x={k: float(v[:, 1].mean()) for k, v in samples.items()},
                coverage=coverage)
