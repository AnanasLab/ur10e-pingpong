#!/bin/bash
set -euo pipefail
lo=$1; hi=$2; tag=$3; N=${4:-6}
for ((j=0;j<N;j++)); do
    bash run.sh generate.py "$j" "$N" "$lo" "$hi" "$tag" > "logs/$tag-$j.log" 2>&1 &
    ids="${ids:-} $!"
done
rc=0
for id in $ids; do wait "$id" || rc=1; done
if ((rc)); then tail -n12 logs/"$tag"-*.log;exit 1;fi
wc -l "$tag"-*.jsonl
