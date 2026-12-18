"""Cut the small test fixture tests/thunder_supermimic_contract_fixture.npz out of a full simulator trace recorded by
tests/thunder_supermimic_record_sim_trace.py (NumPy only).

Usage: python tests/thunder_supermimic_make_fixture.py <trace.npz> [--envs 8 11 18 26 35 39 50 59]

The default envs of the 64-env trace (seed 770302, 16 rows per family): two per reset family, including the four that end
early (carried or bottom cube leaves the table); the others reset at the 160-step time limit. All 200 steps are kept, so
every env crosses one reset."""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('trace', type=Path)
p.add_argument('--envs', type=int, nargs='+', default=[8, 11, 18, 26, 35, 39, 50, 59])
p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'thunder_supermimic_contract_fixture.npz')
a = p.parse_args()
z = np.load(a.trace)
meta = json.loads(str(z['meta']))
meta.update(source_trace=str(a.trace), source_envs=a.envs, source_shape=list(z['done'].shape))
keep = [k for k in z.files if k != 'meta']
np.savez_compressed(a.out, meta=json.dumps(meta), **{k: z[k][a.envs] for k in keep})
print(a.out, {k: z[k][a.envs].shape for k in keep}, f'{a.out.stat().st_size / 1e6:.2f} MB')
