#!/bin/bash
D=/workspace/procrustes/results/parte3_causal_arch
cd /workspace/procrustes/shape_peak/experiments/00_lib
Q=/workspace/.hf_home/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
echo "start $(date -u)" >> $D/status.txt
OUT=$D/group_capital2hop MNAME_OVERRIDE=Qwen2.5-7B-Instruct /venv/main/bin/python group.py qwen capital2hop ans $Q > $D/group_capital2hop.log 2>&1
echo "capital2hop rc=$? $(date -u)" >> $D/status.txt
while pgrep -f llama_dl >/dev/null; do sleep 10; done
LP=$(cat $D/llama_path.txt 2>/dev/null)
echo "llama path=$LP" >> $D/status.txt
if [ -n "$LP" ]; then
  cd /workspace/procrustes
  /venv/main/bin/python shape_run.py "$LP" Meta-Llama-3.1-8B-Instruct month,city,capital2hop,continent,weekday,hour,letter,color,emotion,ctxcolor > $D/shape_run_llama.log 2>&1
  echo "llama shape_run rc=$? $(date -u)" >> $D/status.txt
  /venv/main/bin/python $D/trace_paris.py "$LP" Meta-Llama-3.1-8B-Instruct > $D/paris_llama.log 2>&1
  echo "llama paris rc=$? $(date -u)" >> $D/status.txt
  cd /workspace/procrustes/shape_peak/experiments/00_lib
fi
OUT=$D/group_city_full MNAME_OVERRIDE=Qwen2.5-7B-Instruct /venv/main/bin/python group.py qwen city ans $Q > $D/group_city_full.log 2>&1
echo "city_full rc=$? $(date -u)" >> $D/status.txt
echo ALLDONE >> $D/status.txt
