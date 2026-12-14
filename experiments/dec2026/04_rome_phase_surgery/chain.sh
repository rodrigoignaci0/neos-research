#!/bin/bash
D=/workspace/procrustes/results/parte4_cirugia_llama
Q=/workspace/.hf_home/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
LP=$(cat /workspace/procrustes/results/parte3_causal_arch/llama_path.txt)
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
cd $D
echo "start $(date -u)" >> status.txt
/venv/main/bin/python rome_phase_surgery.py $Q $D/rome --verify --layers 23 > rome_verify.log 2>&1
echo "verify rc=$? $(date -u)" >> status.txt
/venv/main/bin/python rome_phase_surgery.py $Q $D/rome --steps 30 > rome_sweep.log 2>&1
echo "sweep rc=$? $(date -u)" >> status.txt
cd /workspace/procrustes/shape_peak/experiments/00_lib
OUT=$D/llama_group_month MNAME_OVERRIDE=Meta-Llama-3.1-8B-Instruct /venv/main/bin/python group.py llama month ans $LP > $D/llama_group_month.log 2>&1
echo "llama month rc=$? $(date -u)" >> $D/status.txt
OUT=$D/llama_group_capital2hop MNAME_OVERRIDE=Meta-Llama-3.1-8B-Instruct LAYERS=1,2,3,9,14,16,18,19,20,21,22,23,25,28,31 /venv/main/bin/python group.py llama capital2hop ans $LP > $D/llama_group_capital2hop.log 2>&1
echo "llama capital2hop rc=$? $(date -u)" >> $D/status.txt
echo ALLDONE >> $D/status.txt
