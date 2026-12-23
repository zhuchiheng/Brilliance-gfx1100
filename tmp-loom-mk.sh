#!/bin/bash
# mk.sh OUT : build + kvq + draft depth (D, default 0); extra choices in X
cd "${WORK:?set WORK to your work directory, see README}"; out=$1; rm -rf $out
# QSA_SPLIT_COHORT=4 is required: without it prompts above ~2.1k tokens hang
E="QSA_COMPACT_CACHE=1 QSA_SPLIT_SELECT=1 QSA_GLOBAL_BARRIER=1 QSA_SPLIT_COHORT=4 KERNEL_CONTEXT=524288 $X" CTX=${CTX:-524288} POOL=${POOL:-528384} PF=${PF:-512} ROWS=1 DD=1 TAIL=3 ./build.sh $out || exit 1
python3 kvq.py $out || exit 1
python3 - $out ${D:-0} <<'P'
import json,sys
p=sys.argv[1]+'/model.json'; m=json.load(open(p)); m['presets']['chat']['execution']['draft_depth']=int(sys.argv[2]); json.dump(m,open(p,'w'),indent=1)
P
