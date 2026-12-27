"""Compare matched trajectories from snow_neural.py bench."""
import json
import numpy as np
from snow_neural import RESULT, MODES


def report():
    rows=[json.loads(line) for line in RESULT.read_text().splitlines()]
    groups=[[r for r in rows if r['mode']==m] for m in MODES]
    baseline=groups[0]
    assert len(baseline)==16
    for group in groups:
        assert [(r['seed'],r['rho'],r['rate']) for r in group]==[
            (r['seed'],r['rho'],r['rate']) for r in baseline]
        errors=[abs(r['peak'][1]/b['peak'][1]-1)*100 for r,b in zip(group,baseline)]
        print(group[0]['mode'],{k:sum(r[k] for r in group) for k in
              ('cpu','iterations','inference','tried','rejected')},
              'peak % mean/max',np.mean(errors),max(errors),
              'same events',sum(r['events']==b['events'] for r,b in zip(group,baseline)),
              'max force kPa',max(r['force_error'] for r in group),
              'work residual median %',np.median([100*abs(r['residual']/r['work']) for r in group]),
              'events',sum(len(r['events']) for r in group))


if __name__=='__main__':
    report()
