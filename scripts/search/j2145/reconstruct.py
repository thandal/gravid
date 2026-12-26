"""Optional fresh fit to the DR3 orbital solution and 14 TRES velocities."""
import argparse
import math
from pathlib import Path

import emcee
import numpy as np

from . import ORBIT, read, rows
from .orbits import AU_SECONDS, LB

DAY_S = 86400.
YEAR_D = 365.25
AU_KM = 1.495978707e8
SEARCH_NAMES = ("pb", "x", "e", "om", "t0")
GAIA_PARAM_ORDER = ("ra", "dec", "parallax", "pmra", "pmdec",
                    "a_thiele_innes", "b_thiele_innes", "f_thiele_innes",
                    "g_thiele_innes", "c_thiele_innes", "h_thiele_innes",
                    "center_of_mass_velocity", "eccentricity", "period",
                    "t_periastron")


def solve_kepler(mean_anomaly, eccentricity, iterations=40):
    e = eccentricity
    ea = mean_anomaly + e * np.sin(mean_anomaly)
    for _ in range(iterations):
        ea = ea - (ea - e * np.sin(ea) - mean_anomaly) / (1.0 - e * np.cos(ea))
    return ea


def true_anomaly(ea, eccentricity):
    return 2.0 * np.arctan2(np.sqrt(1.0 + eccentricity) * np.sin(0.5 * ea),
                            np.sqrt(1.0 - eccentricity) * np.cos(0.5 * ea))


def tcb_mjd_to_tdb(t):
    return t - LB * (t - 43144.0003725)


def circular_center(angles, reference):
    """Unwrap angles onto the continuous branch nearest the reference."""
    return reference + np.angle(np.exp(1j * (angles - reference)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new .npz file")
    args = parser.parse_args()
    source = read(ORBIT / "elbadry2026.json")
    nss, = rows(ORBIT / "gaia_dr3.csv")
    index = {name: i for i, name in enumerate(GAIA_PARAM_ORDER)}
    values = np.asarray([float(nss[name]) for name in GAIA_PARAM_ORDER])
    sigmas = np.asarray([float(nss[name + "_error"])
                         for name in GAIA_PARAM_ORDER])
    dec_rad = math.radians(values[index["dec"]])
    sigmas[index["ra"]] /= 3.6e6 * math.cos(dec_rad)
    sigmas[index["dec"]] /= 3.6e6
    lower = np.zeros((len(index), len(index)))
    lower[np.tril_indices(len(index), -1)] = np.fromstring(nss["corr_vec"].strip("() "), sep=",")
    corr = np.eye(len(index)) + lower + lower.T
    covariance = corr * np.outer(sigmas, sigmas)
    covariance_inverse = np.linalg.inv(covariance)
    gaia_mean = values.copy()
    zpt = float(source["gaia_zeropoint_input"]["lindegren_z_mas"])
    gaia_mean[index["parallax"]] -= zpt

    rv = np.asarray([row[:3] for row in source["rv_rows"]], dtype=float)
    published = source["table5_posterior_summary"]
    m1_mean, m1_sigma = map(float, source["m1_prior_Msun"])

    # Sampling coordinates follow the paper: log P, periastron phase,
    # sqrt(e)(cos omega, sin omega), log M2, and log jitter.  Angles below
    # use the Gaia internal luminous-star branch.  Table 5 folds inclination
    # and reports the equivalent unseen-companion omega/node branch.
    p50 = {name: float(row[1]) for name, row in published.items()}
    period0 = p50["period_days"]
    tp_raw0 = p50["t_periastron_bjd"] - 2457389.0
    omega_star0 = math.radians(p50["omega_deg"] + 180.0)
    node0 = math.radians(p50["node_deg"] - 180.0)
    inc0 = math.radians(180.0 - p50["inclination_deg"])
    sqrt_e0 = math.sqrt(p50["eccentricity"])
    center = np.asarray([
        values[index["ra"]], values[index["dec"]], p50["parallax_mas"],
        values[index["pmra"]], values[index["pmdec"]], math.log(period0),
        tp_raw0 / period0, sqrt_e0 * math.cos(omega_star0),
        sqrt_e0 * math.sin(omega_star0), node0, inc0, p50["gamma_kms"],
        p50["m1_Msun"], math.log(p50["m2_Msun"]),
        math.log(p50["jitter_kms"]),
    ])
    scale = np.asarray([
        sigmas[index["ra"]], sigmas[index["dec"]], 0.02,
        sigmas[index["pmra"]], sigmas[index["pmdec"]], 3e-4, 1.5e-3,
        2.5e-3, 2.5e-3, 8e-3, 8e-3, 0.03, 0.05, 0.025, 0.5,
    ])

    def unpack(q: np.ndarray) -> dict[str, np.ndarray]:
        u = center + np.asarray(q, dtype=float) * scale
        period = np.exp(u[..., 5])
        ecc = u[..., 7] ** 2 + u[..., 8] ** 2
        omega = np.mod(np.arctan2(u[..., 8], u[..., 7]), 2.0 * math.pi)
        return {
            "u": u, "ra": u[..., 0], "dec": u[..., 1],
            "parallax": u[..., 2], "pmra": u[..., 3],
            "pmdec": u[..., 4], "period": period,
            "tp_raw": u[..., 6] * period, "ecc": ecc, "omega": omega,
            "node": np.mod(u[..., 9], 2.0 * math.pi), "inc": u[..., 10],
            "gamma": u[..., 11], "m1": u[..., 12],
            "m2": np.exp(u[..., 13]), "jitter": np.exp(u[..., 14]),
        }

    def evaluate(q: np.ndarray, return_derived: bool = False):
        one = np.asarray(q).ndim == 1
        q2 = np.atleast_2d(q)
        p = unpack(q2)
        n = q2.shape[0]
        valid = (
            (p["parallax"] > 0.1) & (p["parallax"] < 20.0)
            & (p["period"] > 100.0) & (p["period"] < 2000.0)
            & (p["u"][:, 6] > -2.0) & (p["u"][:, 6] < 1.0)
            & (p["ecc"] > 0.0) & (p["ecc"] < 0.99)
            & (p["inc"] > 0.05) & (p["inc"] < math.pi - 0.05)
            & (p["m1"] > 0.2) & (p["m1"] < 3.0)
            & (p["m2"] > 0.2) & (p["m2"] < 5.0)
            & (p["jitter"] > 1e-5) & (p["jitter"] < 10.0))

        sini, cosi = np.sin(p["inc"]), np.cos(p["inc"])
        sino, coso = np.sin(p["omega"]), np.cos(p["omega"])
        sinO, cosO = np.sin(p["node"]), np.cos(p["node"])
        a1 = (((p["period"] / YEAR_D) ** 2 * (p["m1"] + p["m2"]))
              ** (1.0 / 3.0) * p["m2"] / (p["m1"] + p["m2"]))
        a0 = a1 * p["parallax"]
        A = a0 * (coso * cosO - sino * sinO * cosi)
        B = a0 * (coso * sinO + sino * cosO * cosi)
        F = -a0 * (sino * cosO + coso * sinO * cosi)
        G = -a0 * (sino * sinO - coso * cosO * cosi)
        C = a1 * sino * sini
        H = a1 * coso * sini
        gaia_y = np.column_stack([
            p["ra"], p["dec"], p["parallax"], p["pmra"], p["pmdec"],
            A, B, F, G, C, H, p["gamma"], p["ecc"], p["period"],
            p["tp_raw"],
        ])
        delta = gaia_y - gaia_mean
        log_gaia = -0.5 * np.einsum(
            "ni,ij,nj->n", delta, covariance_inverse, delta)

        t_peri_bjd = 2457389.0 + p["tp_raw"]
        k1 = (2.0 * math.pi * a1 * AU_KM * sini
              / (p["period"] * DAY_S * np.sqrt(1.0 - p["ecc"] ** 2)))
        phase = (2.0 * math.pi
                 * (((rv[None, :, 0] - t_peri_bjd[:, None])
                     / p["period"][:, None]) % 1.0))
        ea = solve_kepler(phase, p["ecc"][:, None])
        nu = true_anomaly(ea, p["ecc"][:, None])
        model = (p["gamma"][:, None] + k1[:, None]
                 * (np.cos(nu + p["omega"][:, None])
                    + p["ecc"][:, None] * np.cos(p["omega"][:, None])))
        variance = rv[None, :, 2] ** 2 + p["jitter"][:, None] ** 2
        log_rv = -0.5 * np.sum(
            (rv[None, :, 1] - model) ** 2 / variance
            + np.log(2.0 * math.pi * variance), axis=1)
        log_m1 = -0.5 * ((p["m1"] - m1_mean) / m1_sigma) ** 2
        logp = np.where(valid, log_gaia + log_rv + log_m1, -np.inf)
        if return_derived:
            return logp, p, {"a1": a1, "a0": a0, "k1": k1,
                             "t_peri_bjd": t_peri_bjd}
        return float(logp[0]) if one else logp

    rng = np.random.default_rng(20260827)
    np.random.seed(20260827)
    initial = rng.normal(0.0, 0.08, size=(64, center.size))
    if not np.all(np.isfinite(evaluate(initial))):
        raise SystemExit("non-finite initial walker probability")
    sampler = emcee.EnsembleSampler(
        64, center.size, evaluate, vectorize=True)
    print("burn-in 64 x 1500", flush=True)
    state = sampler.run_mcmc(initial, 1500, progress=False)
    sampler.reset()
    print("production 64 x 3000", flush=True)
    sampler.run_mcmc(state, 3000, progress=False)
    chain = sampler.get_chain(flat=True)
    _lp, p, derived = evaluate(chain, return_derived=True)

    # Published Table 5 branch for validation.
    reported = {
        "period_days": p["period"],
        "t_periastron_bjd": derived["t_peri_bjd"],
        "eccentricity": p["ecc"],
        "omega_deg": np.degrees(np.mod(p["omega"] + math.pi,
                                        2.0 * math.pi)),
        "node_deg": np.degrees(np.mod(p["node"] + math.pi,
                                       2.0 * math.pi)),
        "inclination_deg": 180.0 - np.degrees(p["inc"]),
        "parallax_mas": p["parallax"], "gamma_kms": p["gamma"],
        "m1_Msun": p["m1"], "m2_Msun": p["m2"],
        "jitter_kms": p["jitter"], "k1_kms": derived["k1"],
        "a0_mas": derived["a0"],
    }
    max_delta = 0.0
    for name, sample in reported.items():
        reconstructed = np.quantile(sample, [0.16, 0.5, 0.84])
        target = np.asarray(published[name][:3], dtype=float)
        width = 0.5 * (target[2] - target[0])
        delta = np.abs(reconstructed - target) / width
        max_delta = max(max_delta, float(np.max(delta)))

    acceptance = float(np.mean(sampler.acceptance_fraction))
    try:
        tau = sampler.get_autocorr_time(tol=0).tolist()
    except emcee.autocorr.AutocorrError:
        tau = None
    max_tau = max(tau) if tau else None
    checks = {
        "sample_count_matches_paper": len(chain) == 192000,
        "acceptance_fraction_reasonable": 0.1 < acceptance < 0.7,
        "production_length_at_least_15_autocorrelation_times": (
            max_tau is not None and 3000 / max_tau >= 15.0),
        "published_quantiles_reproduced": max_delta <= 0.75,
    }

    # Transform to the production search basis.  The unseen-companion omega
    # is the Table 5 branch.  Times and intervals follow the production TDB
    # convention used by the 2024 posterior.
    x_ns = (derived["a1"] * p["m1"] / p["m2"] * np.sin(p["inc"])
            * AU_SECONDS * (1.0 - LB))
    pb = p["period"] * DAY_S * (1.0 - LB)
    om_ns = np.mod(p["omega"] + math.pi, 2.0 * math.pi)
    t0_mjd_tdb = tcb_mjd_to_tdb(derived["t_peri_bjd"] - 2400000.5)
    t0 = (t0_mjd_tdb - 44244.0) * DAY_S
    search = np.column_stack([pb, x_ns, p["ecc"], om_ns, t0])
    search[:, 3] = circular_center(search[:, 3], math.radians(
        p50["omega_deg"]))
    mean = np.mean(search, axis=0)
    cov = np.cov(search, rowvar=False)

    if not all(checks.values()):
        raise ValueError(checks)
    print("Maximum quantile discrepancy in published half-widths", max_delta)
    take = np.linspace(0, len(search) - 1, 20000, dtype=np.int64)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, mean=mean, cov=cov, names=SEARCH_NAMES, samples=search[take])


if __name__ == "__main__":
    main()
