#!/bin/bash
cd /workspace/procrustes/shape_peak/experiments/00_lib
/venv/main/bin/pip install -q scikit-learn pandas > /workspace/procrustes/results/parte1_causal_neos/pip.log 2>&1
P=/workspace/.hf_home/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
for T in month city; do
  OUT=/workspace/procrustes/results/parte1_causal_neos/group_$T MNAME_OVERRIDE=Qwen2.5-7B-Instruct /venv/main/bin/python group.py qwen $T ans $P > /workspace/procrustes/results/parte1_causal_neos/group_$T.log 2>&1
  echo "$T rc=$?" >> /workspace/procrustes/results/parte1_causal_neos/status.txt
done
echo DONE >> /workspace/procrustes/results/parte1_causal_neos/status.txt
