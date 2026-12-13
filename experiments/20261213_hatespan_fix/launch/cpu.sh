#!/usr/bin/env bash
set -euo pipefail
hostname
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=$HOME/miniconda3/envs/HateVideo/bin/python
D=experiments/20261213_hatespan_fix
out=runs/20261214_supplement/$3/$1
"$P" -u "$D/supplement.py" "$1" "$2" --name "$3" --folder "${4:-windows}"
if [[ "$2" == cpu || "$2" == windows ]]; then
  arm=full
  if [[ "$2" == windows ]];then arm=w8;fi
  "$P" - "$out" "$1" "$arm" <<'PY'
import numpy as np,json,sys
def loads(path):
 return {r['video_id']:r['score_curve'] for r in map(json.loads, open(path+'/predictions.jsonl'))}
a=loads(sys.argv[1]+'/results/'+sys.argv[3])
b=loads('runs/20261213_hatespan_fix/'+sys.argv[2]+'/results/full')
assert a.keys()==b.keys()
for k in a: np.testing.assert_allclose(a[k],b[k],rtol=0,atol=1e-12)
print('REPRODUCED',len(a))
PY
fi
"$P" -u "$D/evaluate_arms.py" "$out"
