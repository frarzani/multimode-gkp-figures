"""Verify the simulation files, archived inputs and the ratios reported in Sec. VII."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE / 'reference'


def verify_files():
    files = (HERE / 'SHA256SUMS').read_text().splitlines()
    for line in files:
        expected, path = line.split('  ', 1)
        if hashlib.sha256((HERE / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Checksum failed for {path}')
    print(f'Checked {len(files)} simulation files')
    root = HERE.parent
    if (root / 'reproduce.py').is_file():
        for path in [REF / 'bell_mc.csv', *sorted(REF.glob('*.npz'))]:
            if path.read_bytes() != (root / 'data' / path.name).read_bytes():
                raise ValueError(f'Plot input differs from simulation reference for {path.name}')
        print('Bell and cQED figure inputs agree with the plotting package')


def verify_table():
    # The reduced interval includes the signed weight residual. For SUM, the
    # positive truncation deficit is accounted for separately in the ratio.
    rows = json.loads((REF / 'cqed.json').read_text())
    for dev, ratios in [('Nord', (6.59, 1.51)), ('Yale', (5.36, 1.28))]:
        red, total = rows[dev]['reduced'], rows[dev]['sum']
        for q, expected in zip(('F', 'F4'), ratios):
            for row in (red, total):
                if not 0 <= row[q][0] <= row[q][1] <= 1 or not 0 <= row['u'][q] < 1:
                    raise ValueError(f'Invalid interval or uncertainty for {dev} {q}')
            lower = red[q][0] - red['u'][q]
            upper = total[q][1] + total['u'][q] + max(0, total['truncation_deficit'])
            ratio = lower / upper
            if not math.isclose(ratio, expected, abs_tol=0.005, rel_tol=0):
                raise ValueError(f'Unexpected ratio for {dev} {q}: {ratio}')
            print(f'{dev} {q} from archived intervals and numerical uncertainties: {ratio:.2f}')


if __name__ == '__main__':
    verify_files()
    verify_table()
