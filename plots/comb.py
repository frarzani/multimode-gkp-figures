"""Finite energy qunaught characteristic function and output squeezing.

A stabilizer probe after attenuation has length sqrt(tau) times its
initial length. M is the direct measurement factor, B the back-action
factor at this rescaled argument. Units have [q,p]=i.
"""

from functools import lru_cache

import numpy as np


def effective_db(expectation, beta_norm_sq):
    return -10 * np.log10(-4 * np.log(np.abs(expectation)) / beta_norm_sq)


def width_from_db(db):
    return 10.0 ** (-db / 20.0)


@lru_cache(maxsize=1024)
def factors(width, tau=1.0):
    # Momentum peaks at sqrt(2 pi) k, envelope amplitudes exp(-pi width^2 k^2).
    cutoff = max(12, int(np.ceil(8 / width)))
    k = np.arange(-cutoff, cutoff + 1, dtype=float)
    i, j = k[:, None], k[None, :]
    weights = np.exp(-np.pi * width**2 * (i * i + j * j))

    def overlap(a):
        return weights * np.exp(-np.pi * (i - j + a) ** 2 / (2 * width**2))

    t = np.sqrt(tau)
    norm = overlap(0).sum()
    M = overlap(t).sum() / norm
    B = (
        np.exp(-np.pi * tau * width**2 / 2)
        * (overlap(0) * np.cos(np.pi * t * (i + j))).sum()
        / norm
    )
    return M, B


def sensor_factors(widths):
    return np.array([factors(float(w)) for w in widths]).T


def squeezing(s, tau, norm_over_pi, n_back, input_db=None, direct=0):
    """Characteristic function of an inherited or imposed generator.

    n_back and direct count qunaught factors B and M. The Gaussian term
    occurs only for inherited generators. The final exponential is the
    vacuum noise of uniform output loss.
    """
    M, B = factors(width_from_db(s), tau)
    norm = norm_over_pi * np.pi
    var = 0 if input_db is None else width_from_db(input_db) ** 2
    chi = M**direct * B**n_back * np.exp(-norm * (1 - tau + tau * var) / 4)
    return float(effective_db(chi, norm))


def bell(protocol, a, s, t, obs):
    local = obs in ("Sp1", "Sq2")
    length = 4 if local else 2
    if protocol == "standard":
        # Balanced beam splitter on a product of two momentum combs.
        power = 2 if local else 1
        back = power if obs in ("X", "Sq2") else 0
        return squeezing(s, t, length, back, direct=power - back)
    if local:
        return squeezing(s, t, length, 0, direct=1)
    if protocol == "reference":
        return squeezing(s, t, length, 1, direct=1)
    return squeezing(s, t, length, 1, input_db=a)


def ghz(protocol, s, t, probe):
    # A inherits L1,L2,L3. B inherits E1,E2,E3. Each nonzero
    # symplectic pairing in the GHZ example supplies one factor B.
    length = {"L1": 4, "L2": 4, "L3": 4, "E1": 2, "E2": 2, "E3": 3}[probe]
    inherited = probe[0] == ("L" if protocol.endswith("_a") else "E")
    n = (2 if probe in ("L2", "E1") else 1) if inherited else 0
    use_input = inherited and protocol.startswith("half")
    return squeezing(s, t, length, n, 12 if use_input else None, int(not use_input))


def single_rows():
    rows = []
    for code, n in [("square", 4.0), ("hexagonal", 2 / np.sqrt(3))]:
        for a in [6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20]:
            for s in [6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20]:
                for t in (1.0, 0.99, 0.95):
                    M, B = factors(width_from_db(s), t)
                    for p in ("reduced", "reference"):
                        chi = (
                            (
                                np.exp(-t * n * np.pi * width_from_db(a) ** 2 / 4)
                                if p == "reduced"
                                else M
                            )
                            * B
                            * np.exp(-(1 - t) * n * np.pi / 4)
                        )
                        rows.append(
                            dict(
                                observable="inherited",
                                ansatz_db=a,
                                sensor_db=s,
                                T=t,
                                code=code,
                                protocol=p,
                                beta_q=0,
                                beta_p=-np.sqrt(n * np.pi),
                                chi_real=chi,
                                chi_imag=0.0,
                                effective_squeezing_db=effective_db(chi, n * np.pi),
                            )
                        )
    return rows
