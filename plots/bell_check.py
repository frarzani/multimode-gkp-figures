"""Check the Bell pulse sequences by evolving a grid spinor in each canonical pair."""

import csv
import io
import math
import sys
from pathlib import Path

import numpy as np

SP = math.sqrt(math.pi)
U = {1: [0.0], 2: [0.0, 0.045], 3: [0.0, 0.053, 0.033]}
M = 64  # grid points per sqrt(pi)
L_UNITS = 18  # half-width of the grid in units of sqrt(pi)


def vw(N):
    v = [-SP * 2 ** (N - 1)] + [SP * 2 ** (N - k) for k in range(2, N + 1)]
    w = [-(SP / 4) * 2.0 ** (-(N - k)) for k in range(1, N)] + [SP / 4]
    return v, w


def shift(f, n):
    """g(Q) = f(Q + n h): new array value at index i is the old at i + n."""
    g = np.zeros_like(f)
    if n > 0:
        g[:-n] = f[n:]
    elif n < 0:
        g[-n:] = f[:n]
    else:
        g[:] = f
    return g


def rot(psi0, psi1, a, Q):
    """exp(i a Q sigma_y) = cos(aQ) + i sigma_y sin(aQ); i sigma_y = [[0,1],[-1,0]]."""
    c, s = np.cos(a * Q), np.sin(a * Q)
    return c * psi0 + s * psi1, -s * psi0 + c * psi1


def run_sequence(psi_in, Q, N):
    """Return the two qubit components after the N-round sequence (qubit in |0>)."""
    v, w = vw(N)
    u = U[N]
    psi0, psi1 = psi_in.astype(complex), np.zeros_like(psi_in, dtype=complex)
    for k in range(N):
        psi0, psi1 = rot(psi0, psi1, u[k], Q)  # U_k
        n = int(round(v[k] / SP)) * M  # V_k: shift by -/+ v
        plus, minus = (psi0 + psi1) / math.sqrt(2), (psi0 - psi1) / math.sqrt(2)
        plus, minus = shift(plus, n), shift(minus, -n)  # +1 branch: Q -> Q - v
        psi0, psi1 = (plus + minus) / math.sqrt(2), (plus - minus) / math.sqrt(2)
        psi0, psi1 = rot(psi0, psi1, w[k], Q)  # W_k
    return psi0, psi1


def expectations(Delta, N, extra_P_var):
    h = SP / M
    Q = h * np.arange(-L_UNITS * M, L_UNITS * M + 1)
    base = np.exp(-(Q**2) / (4 * Delta**2))  # Var Q = Delta^2
    base /= math.sqrt(np.sum(np.abs(base) ** 2) * h)
    if extra_P_var > 0:
        x, wts = np.polynomial.hermite_e.hermegauss(60)  # weight exp(-x^2/2)
        kicks, wts = x * math.sqrt(extra_P_var), wts / wts.sum()
    else:
        kicks, wts = np.array([0.0]), np.array([1.0])
    S_eta, S_xi, norm = 0j, 0j, 0.0
    two = 2 * M  # 2 sqrt(pi) in grid steps
    for d, wt in zip(kicks, wts):
        psi0, psi1 = run_sequence(base * np.exp(1j * d * Q), Q, N)
        dens = np.abs(psi0) ** 2 + np.abs(psi1) ** 2
        norm += wt * np.sum(dens) * h
        S_xi += wt * np.sum(dens * np.exp(1j * SP * Q)) * h
        S_eta += (
            wt
            * np.sum(
                np.conj(psi0) * shift(psi0, two) + np.conj(psi1) * shift(psi1, two)
            )
            * h
        )
    return abs(S_eta) / norm, abs(S_xi) / norm, norm


def reduced_covariance(r):
    """Covariance of B F_2 S(-r)|vac>^2 in (Q1,Q2,P1,P2) of the second circuit."""
    D2 = math.exp(-2 * r)
    # input after F_2, (q1,q2,p1,p2): mode 1 p-squeezed, mode 2 q-squeezed
    V = np.diag([1 / (2 * D2), D2 / 2, D2 / 2, 1 / (2 * D2)])
    c = s = 1 / math.sqrt(2)
    R = np.array([[c, -s], [s, c]])  # B^dag x B = R x (q's, p's)
    Bh = np.block([[R, np.zeros((2, 2))], [np.zeros((2, 2)), R]])
    # Heisenberg: output moments of x are input moments of Bh x
    Vout = Bh @ V @ Bh.T
    T = np.array(
        [
            [0, 0, -1, -1],  # Q1 = -(p1+p2)
            [1, -1, 0, 0],  # Q2 = q1 - q2
            [1, 0, 0, 0],  # P1 = q1
            [0, 0, 0, -1],
        ]
    )  # P2 = -p2
    return T @ Vout @ T.T


def stored():
    txt = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "bell_noiseless_native_values.csv"
    ).read_text()
    out = {}
    for row in csv.DictReader(io.StringIO(txt)):
        out[(row["protocol"], int(row["N"]), float(row["r"]), row["generator"])] = (
            float(row["contrast"])
        )
    return out


def main():
    data = stored()
    worst = 0.0
    # 1. reduced covariance of the squeezed-input circuit
    for r in (0.0, 0.5, 1.5):
        C = reduced_covariance(r)
        D2 = math.exp(-2 * r)
        expect = np.array(
            [
                [D2, 0, 0, D2 / 2],
                [0, D2, D2 / 2, 0],
                [0, D2 / 2, 1 / (4 * D2) + D2 / 4, 0],
                [D2 / 2, 0, 0, 1 / (4 * D2) + D2 / 4],
            ]
        )
        err = np.max(np.abs(C - expect))
        print(f"covariance (Q1,Q2,P1,P2) at r={r}: max |numeric - formula| = {err:.1e}")
        worst = max(worst, err)
    # 2. N = 1 closed form, Eq. (qubit-one-round-channel): |<T>| = (1 - <T^2>)/2
    for Delta in (1.0, 0.6):
        for extra in (0.0, Delta**2 / 4):
            got = expectations(Delta, 1, extra)[0]
            varP = 1 / (4 * Delta**2) + extra
            ref = (1 - math.exp(-8 * math.pi * varP)) / 2
            print(
                f"N=1 Delta={Delta} extra P var={extra:.3f}: grid {got:.12f}  closed form {ref:.12f}"
            )
            worst = max(worst, abs(got - ref))
    # 3. stored Fig. 6 values
    print(
        "\nprotocol N    r   |<S_eta>| grid   stored          |diff|    |<S_xi>| grid  e^{-pi D^2/2}"
    )
    for prot, gen_eta, gen_xi in (
        ("eth", "Q_plus", "P_plus"),
        ("half", "S_p1", "P_plus"),
    ):
        for N in (2, 3):
            for r in (0.0, 0.25, 0.5, 1.0, 1.25, 1.5):
                Delta = math.exp(-r)
                extra = 0.0 if prot == "eth" else Delta**2 / 4
                s_eta, s_xi, norm = expectations(Delta, N, extra)
                ref_eta = data[(prot, N, r, gen_eta)]
                ref_xi = data[(prot, N, r, gen_xi)]
                d = abs(s_eta - ref_eta)
                worst = max(worst, d, abs(s_xi - ref_xi), abs(norm - 1))
                print(
                    f"{prot:5} {N} {r:5.2f}   {s_eta:.10f}  {ref_eta:.10f}  {d:.1e}   "
                    f"{s_xi:.10f}   {math.exp(-math.pi * Delta**2 / 2):.10f}"
                )
    print(f"\nlargest discrepancy: {worst:.2e}")
    if worst > 1e-8:
        print("FAIL")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
