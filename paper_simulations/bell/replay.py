"""Generate fresh Fig. 11 Bell Monte Carlo estimates using the paper seeds."""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'vendor'))
from halfstab_pra.mc import run_cell

PROTOCOL = json.loads((HERE / 'protocol.json').read_text())
FIELDS = ('route', 'sampler', 'rejection_method', 'feedforward', 'master_seed',
          'block_shots', 'min_shots', 'max_shots', 'target_95_half_width_db',
          'exact_gate_z', 'exact_absolute_tolerance')


def fingerprint():
    digest = hashlib.sha256()
    for path in sorted(HERE.rglob('*.py')):
        digest.update(path.relative_to(HERE).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def simulate(row, output, digest):
    task = {k: PROTOCOL[k] for k in FIELDS}
    task.update(resource_db=float(row['resource_db']), sensor_db=float(row['sensor_db']),
                family=PROTOCOL['families'][0], resource_ansatz=PROTOCOL['resource_ansatzes'][0],
                kmax=int(row['kmax']), implementation_fingerprint=digest, output_root=str(output))
    cell = run_cell(task)
    if not cell['production_gate'] or cell['shots'] != PROTOCOL['shots_per_cell']:
        raise RuntimeError(f"Failed statistical checks for {cell['cell_id']}")
    metric = cell['route_metrics']['inherited_q0_minus_q1']
    result = dict(cell_id=cell['cell_id'], route=task['route'], family=task['family'],
                  resource_ansatz=task['resource_ansatz'], resource_db=task['resource_db'],
                  sensor_db=task['sensor_db'], kmax=task['kmax'], shots=cell['shots'],
                  output_effective_squeezing_db=metric['directional_db'],
                  exact_output_effective_squeezing_db=metric['exact_directional_db'],
                  pointwise_95_half_width_db=metric['pointwise_95_half_width_db'],
                  cell_maximum_95_half_width_db=cell['maximum_pointwise_95_half_width_db'],
                  exact_complex_gate=cell['exact_complex_gate'], precision_gate=cell['precision_gate'],
                  production_gate=cell['production_gate'], sampler_failures=cell['sampler_audit']['failures'])
    for k, v in result.items():
        match = (math.isclose(v, float(row[k]), rel_tol=0, abs_tol=1e-7)
                 if isinstance(v, float) else str(v) == row[k])
        if not match:
            raise ValueError(f"{cell['cell_id']} {k}: computed {v}, archived {row[k]}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--cell', nargs=2, type=float, metavar=('INPUT_DB', 'SENSOR_DB'))
    group.add_argument('--all', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('runs/bell'))
    args = parser.parse_args()
    with (HERE.parent / 'reference/bell_mc.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    grid = {(r, s) for r in PROTOCOL['resource_grid_db'] for s in PROTOCOL['sensor_grid_db']}
    if len(rows) != len(grid) or {(float(r['resource_db']), float(r['sensor_db'])) for r in rows} != grid:
        raise ValueError('Incorrect or incomplete cutoff grid')
    if args.cell:
        rows = [r for r in rows if [float(r['resource_db']), float(r['sensor_db'])] == args.cell]
        if not rows:
            parser.error('Choose the input and sensor from 6, 8, ..., 20 dB')
    digest = fingerprint()
    results = []
    for row in rows:
        result = simulate(row, args.out, digest)
        results.append(result)
        print(result['cell_id'], result['shots'], result['output_effective_squeezing_db'], 'dB PASS', flush=True)
    if args.all:
        with (args.out / 'bell_mc.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(results)


if __name__ == '__main__':
    main()
