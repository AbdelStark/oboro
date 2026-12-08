#!/bin/bash
# Issue every tile of one recorded reply as the hosted session does (10 concurrent
# lanes; 2 tile workers, 4 on the head; PARALLEL, WORKERS and HEAD_WORKERS override) for each NAME=SOURCE=RUSTFLAGS build given,
# then print wall time, summed phase times, the claims digest and a verifying pass.
# Usage: issuer_full_reply.sh NAME=SRC=RUSTFLAGS...
set -euo pipefail
# Inputs are the node-local registration and recorded request on h100-sxm-8-0.
sess=/tmp/oboro198S-9454.eQNsyrB0
rec=/tmp/oboro198-long-numeric-dZkPPk6u/output
model=/tmp/oboro192-fidelity-nHiQuidq/model
w=/tmp/oboro-claude-full; mkdir -p $w
# As the hosted session does; GLIBC_TUNABLES= turns huge pages off.
export GLIBC_TUNABLES=${GLIBC_TUNABLES-glibc.malloc.hugetlb=1}
export RUSTUP_TOOLCHAIN=1.95.0 PATH=$HOME/.cargo/bin:$HOME/cuda-12.8/bin:$PATH CUDA_HOME=$HOME/cuda-12.8
nproc; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
shards=$(echo $model/*.safetensors)
pin=$(sha512sum $sess/enrolled/public/registry.bin | cut -d' ' -f1)
ipin=$(sha512sum $sess/enrolled/private/embedding-index.bin | cut -d' ' -f1)
req=$w/request.bin; rm -f $req
python3 -c "import json;print(json.dumps([r['input'] for r in json.load(open('$rec/positions.json'))[:512]]))" > $w/prompt.json
python3 "$(dirname "$0")/request.py" $w/prompt.json $rec/reply.json $req
rpin=$(sha512sum $req | cut -d' ' -f1)
toks=$(python3 -c "import struct;d=open('$req','rb').read();print(' '.join(map(str,struct.unpack_from('<1024I',d,16)[:-1])))")
ranges="224 225 ${HEAD_WORKERS:-4}"; for i in $(seq 0 7 217); do ranges="$ranges;$i $((i+7)) ${WORKERS:-2}"; done
for spec in "$@"; do
  IFS== read name src flags <<<"$spec"; src=${src/\$HOME/$HOME}
  rsync -a --delete --exclude target $src/ $w/src-$name/
  (cd $w/src-$name && RUSTFLAGS="$flags" OBORO_CUDA_ARCH=sm_90a CARGO_TARGET_DIR=$w/target-$name \
     cargo build --offline --locked --release -p oboro --features cuda,simd-sha512 --example prove_llama_singleton 2>&1 | tail -1)
  iss=$w/target-$name/release/examples/prove_llama_singleton
  r=$w/r-$name; rm -rf $r; mkdir -p $r/logs
  $iss open-enrolled-embedding $sess/enrolled $pin $ipin $r/embeddings $toks -- $shards > $r/open.json
  python3 - $r $sess/enrolled/public/registry.bin $req <<'PY'
import os, sys
from pathlib import Path
r, reg, req = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
for pos in range(1023):
    g = r / "run" / f"{pos//32:02}" / "public"
    if pos % 32 == 0:
        (g / "embeddings").mkdir(parents=True); os.link(reg, g / "registry.bin"); os.link(req, g / "request.bin")
    e = g / "embeddings" / str(pos % 32); e.mkdir()
    os.link(r / "embeddings" / str(pos) / "embedding.bin", e / "embedding.bin")
PY
  for pass in issue verify; do
    start=$(date +%s.%N)
    tr ";" "\n" <<<"$ranges" | /usr/bin/time -f "$name $pass cpu user %U sys %S minor faults %R" xargs -P ${PARALLEL:-10} -L 1 bash -c 'OBORO_PACKED_CLAIMS=1 OBORO_TILE_WORKERS=$2 '"$iss reply $r/run $sess/reg/registration $rec/captures.bf16le $pin $rpin"' $0 $1 '"$shards"' > '"$r/logs/$pass"'-$0.json'
    end=$(date +%s.%N)
    python3 - $name $pass $start $end $r/logs <<'PY'
import json, sys, glob
name, phase, a, b, logs = sys.argv[1:]
rows = [json.load(open(f)) for f in glob.glob(f"{logs}/{phase}-*.json")]
keys = [k for k in rows[0] if k.endswith("_us")]
out = {"build": name, "pass": phase, "wall_s": round(float(b) - float(a), 2), "lanes": len(rows),
       "published": sum(r["receipts_published"] for r in rows), "reused": sum(r["receipts_reused"] for r in rows)}
out.update({k[:-3] + "_thread_s": round(sum(r[k] for r in rows) / 1e6, 1) for k in keys})
print(json.dumps(out))
PY
  done
  echo "$name claims digest $(cd $r/run && find . -type f -path '*receipts*' | sort | xargs sha512sum | sha512sum | cut -c1-32)"
  du -sh $r/run
done
