#!/usr/bin/env python3
"""Force MAE (eV/A) and per-atom energy MAE (eV) by total charge from .npz prediction files.
Usage: summarize_by_charge.py [--cls REF.extxyz] name=file.npz ..."""
import sys
import numpy as np
args = sys.argv[1:]; cls = None
if args[0] == "--cls":
    from ase.io import read
    cls = np.array([a.info["cls"] for a in read(args[1], index=":")]); args = args[2:]
for item in args:
    name, f = item.split("=", 1); d = np.load(f, allow_pickle=True)
    n = d["natoms"]; q = d["charge"]; qa = np.repeat(q, n)
    fe = np.abs(d["f_pred"] - d["f_true"]); ee = np.abs(d["e_pred"] - d["e_true"]) / n
    print(f"{name}  ({len(n)} configurations)")
    print("   %-14s F MAE %.4f | E MAE %.4f" % ("all", fe.mean(), ee.mean()))
    for c in (0, 1, -1):
        if (q == c).any():
            print("   q=%+d (%6d)  F MAE %.4f | E MAE %.4f" % (c, (q == c).sum(), fe[qa == c].mean(), ee[q == c].mean()))
    if cls is not None:
        ca = np.repeat(cls, n)
        for k in sorted(set(cls)):
            for lab, m, ma in (("neutral", q == 0, qa == 0), ("ions", q != 0, qa != 0)):
                s = (cls == k) & m
                if s.any(): print("   %-6s %-8s (%5d)  F MAE %.4f" % (k, lab, s.sum(), fe[(ca == k) & ma].mean()))
