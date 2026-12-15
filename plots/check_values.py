"""Numerical reference checks for the main and appendix panels."""

import json
from pathlib import Path
import numpy as np
from comb import bell, single_rows, ghz, sensor_factors, width_from_db


def check_single():
    rows = single_rows()
    db = {
        (r["code"], r["T"], r["protocol"]): r["effective_squeezing_db"]
        for r in rows
        if r["ansatz_db"] == r["sensor_db"] == 20
    }
    assert (
        len(rows)
        == len(
            {
                (r["code"], r["ansatz_db"], r["sensor_db"], r["T"], r["protocol"])
                for r in rows
            }
        )
        == 1728
    )
    for code, expected in [
        ("square", [-1.76, -0.65, 1.09]),
        ("hexagonal", [1.03, 1.09, 2.14]),
    ]:
        gains = [
            db[code, t, "reduced"] - db[code, t, "reference"] for t in (1, 0.99, 0.95)
        ]
        np.testing.assert_allclose(gains, expected, rtol=0, atol=0.005)
        print(code, "20 dB differences in dB", np.round(gains, 5))


def check_multimode():
    for s in range(6, 21, 2):
        for t in (1, 0.99, 0.95):
            for a in range(6, 21, 2):
                for o in ("Sp1", "Sq2"):
                    assert bell("reduced", a, s, t, o) == bell(
                        "reference", None, s, t, o
                    )
                assert bell("reduced", a, s, t, "X") == bell("reduced", a, s, t, "Z")
            for strategy, probes in [
                ("a", ("L1", "L2", "L3")),
                ("b", ("E1", "E2", "E3")),
            ]:
                for probe in probes:
                    for p in ("half_", "reference_"):
                        assert np.isfinite(ghz(p + strategy, s, t, probe))
    print("Bell generator identities and GHZ grids passed")


def check_spins():
    root = Path(__file__).resolve().parents[1]
    params = json.loads((root / "data/pulses.json").read_text())
    for p in params.values():
        M, _ = sensor_factors(np.array([width_from_db(p["sensor_db"])]))
        assert abs(M[0] - p["asymptotic_chi"]) < 1e-8
    rows = json.loads((root / "build/single_pulse.json").read_text())
    assert len(rows) == 104
    for r in rows:
        if r["N"] == 1:
            w = width_from_db(r["input_db"])
            z = (1 - np.exp(-4 * np.pi / w**2)) / 2
            assert abs(r["enforced_db"] + 10 * np.log10(-np.log(z) / np.pi)) < 1e-8
    print("Single-mode pulse checks passed")


if __name__ == "__main__":
    check_single()
    check_multimode()
    check_spins()
