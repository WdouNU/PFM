#!/usr/bin/env python3
"""Verify released hashes and archived results; no model or GPU access."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def close(actual, expected, tolerance=0.00501):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance):
        raise AssertionError(f'Expected {expected}, got {actual}')


def csv_rows(name):
    with (ROOT / 'artifacts/camera_ready' / name).open(newline='') as f:
        return list(csv.DictReader(f))


def cumulative(name, tasks, groups, expected):
    cells = defaultdict(list)
    for row in csv_rows(name):
        key = (row.get('order', 'single'), int(row['seed']), row['arm'])
        cells[key].append(row)
    for key, values in cells.items():
        assert len(values) == tasks and len({x['task'] for x in values}) == tasks, key
    means = defaultdict(list)
    for key, values in cells.items():
        means[key[2]].append(math.fsum(float(x['metric_points']) for x in values) / tasks)
    for arm, value in expected.items():
        assert len(means[arm]) == groups, (name, arm, len(means[arm]))
        close(math.fsum(means[arm]) / groups, value)
    for order, seed, arm in cells:
        if arm == 'no_maintenance':
            no = math.fsum(float(x['metric_points']) for x in cells[order, seed, arm]) / tasks
            pfm = math.fsum(float(x['metric_points']) for x in cells[order, seed, 'cumulative_pfm_kd']) / tasks
            assert pfm > no
    return {k: round(math.fsum(v) / len(v), 5) for k, v in means.items()}


def bert():
    reference = json.loads((ROOT / 'artifacts/bert_replication/reference.json').read_text())
    result = defaultdict(list)
    for seed in [42, 43, 44]:
        with np.load(ROOT / f'artifacts/bert_replication/seed{seed}.npz', allow_pickle=False) as data:
            labels = data['labels']
            assert labels.shape == (1024,) and np.array_equal(np.bincount(labels), [256] * 4)
            assert len(set(data['row_id_hashes'])) == 1024
            for name, key in [('normal_noop', 'normal_noop'), ('normal_pfm_kd', 'normal_pfm'),
                              ('frozen_noop', 'frozen_noop'), ('frozen_pfm_kd', 'frozen_pfm_kd')]:
                value = float(np.mean(data[key].argmax(-1) == labels))
                close(value, reference[str(seed)]['accuracy'][name], 1e-12)
                result[name].append(value * 100)
            for lhs, rhs in [('forward_shared_transplant', 'normal_noop'),
                             ('reverse_shared_transplant', 'acquisition'),
                             ('private_repair_transplant', 'normal_pfm')]:
                assert np.array_equal(data[lhs], data[rhs]), (seed, lhs)
    for name, expected in {'normal_noop': 75.68, 'normal_pfm_kd': 86.13,
                           'frozen_noop': 89.26, 'frozen_pfm_kd': 89.39}.items():
        close(math.fsum(result[name]) / 3, expected)
    return {k: round(math.fsum(v) / 3, 5) for k, v in result.items()}


def main():
    count = 0
    for line in (ROOT / 'MANIFEST.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT / name.strip()).read_bytes()).hexdigest() == digest, name
        count += 1
    subprocess.run([sys.executable, str(ROOT / 'scripts/verify_artifacts.py')], check=True, cwd=ROOT)
    result = {
        'files_verified': count,
        'tweeteval_orders': cumulative('tweeteval_orders.csv', 6, 9, {
            'no_maintenance': 71.72, 'cumulative_pfm_kd': 79.40, 'independent_main_exposure': 80.79}),
        'glue': cumulative('glue.csv', 6, 3, {
            'no_maintenance': 81.12, 'cumulative_pfm_kd': 84.76, 'independent_main_exposure': 85.26}),
        'twelve_tasks': cumulative('twelve_tasks.csv', 12, 3, {
            'no_maintenance': 58.19, 'cumulative_pfm_kd': 78.93, 'fixed_budget_pfm_kd': 65.27}),
        'bert': bert(),
    }
    decisions = csv_rows('persistent_harm_decisions.csv')
    eligible = [x for x in decisions if x['eligible'] == '1']
    persistent = [x for x in decisions if x['persistent_harm'] == '1']
    assert len(decisions) == 36 and len(eligible) == 30 and len(persistent) == 28
    assert all(float(x['endpoint_drop_points']) >= 3 for x in persistent)
    coverage = csv_rows('router_checkpoint_coverage.csv')
    formal = [x for x in coverage if x['scope'] == 'formal_QNLI']
    assert len(formal) == 6 and all(x['router_changed'] == x['routing_weights_changed'] == '0' for x in formal)
    grid = csv_rows('grid_router_coverage.csv')
    assert len(grid) == 36 and all(x['router_endpoint_delta'] == 'not_measured' for x in grid)
    result['persistent_harm'] = {'planned': 36, 'eligible': 30, 'persistent': 28}
    result['router_grid_endpoint_deltas'] = 'not_measured'
    result['training_or_model_forward_run'] = False
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
