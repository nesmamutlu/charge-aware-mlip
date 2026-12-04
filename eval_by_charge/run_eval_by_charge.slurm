#!/bin/bash -l
#SBATCH -J eval_by_charge
#SBATCH --ntasks=1 -c 16
#SBATCH --mem=30G
#SBATCH -t 06:00:00
#SBATCH -o logs/%x_%j.out
# Evaluate checkpoints on a validation set and report errors by total charge. Set the paths below.
E=/path/to/conda/env
export LD_LIBRARY_PATH=$E/lib:$LD_LIBRARY_PATH OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
VAL=/path/to/val.extxyz
A=/path/to/model_a/all_epochs
B=/path/to/model_b/all_epochs
mkdir -p preds logs
for f in preds/a_ep0019.npz preds/a_ep0010.npz preds/b_ep0019.npz; do
  [ -e $f ] && { echo "$f exists - stopping"; exit 1; }; done
$E/bin/python evaluate_charge.py --device cpu --model $A/epoch_0019.ckpt --data $VAL --charge-override 0 \
    --out preds/a_ep0019.npz > logs/a_ep0019.log 2>&1 &
$E/bin/python evaluate_charge.py --device cpu --model $A/epoch_0010.ckpt --data $VAL --charge-override 0 \
    --out preds/a_ep0010.npz > logs/a_ep0010.log 2>&1 &
$E/bin/python evaluate_charge.py --device cpu --model $B/epoch_0019.ckpt --data $VAL \
    --out preds/b_ep0019.npz > logs/b_ep0019.log 2>&1 &
wait
$E/bin/python summarize_by_charge.py \
    a_ep10=preds/a_ep0010.npz \
    a_ep19=preds/a_ep0019.npz b_ep19=preds/b_ep0019.npz
