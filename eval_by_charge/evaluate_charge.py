#!/usr/bin/env python3
"""Predict energies and forces of a NequIP checkpoint on an extxyz set and save them as .npz.

The total charge of a frame is read from info['charge'] (else info['total_charge'], else 0).
  --charge-override Q   give every frame the charge Q instead of its own.
"""
import argparse
import os
import time

import numpy as np
import torch
from ase.io import read

TYPES = ["H", "C", "N", "O", "F", "P", "S", "Cl"]
R_MAX = 6.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="NequIP checkpoint (.ckpt)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames")
    ap.add_argument("--charge-override", type=int, default=None, choices=[-1, 0, 1])
    args = ap.parse_args()
    assert not os.path.exists(args.out), f"{args.out} exists; outputs are never overwritten"

    from nequip.utils.global_state import set_global_state
    set_global_state()
    from nequip.model.saved_models.load_utils import load_saved_model
    from nequip.data import AtomicDataDict, from_ase
    from nequip.data.transforms import ChemicalSpeciesToAtomTypeMapper, NeighborListTransform

    model = load_saved_model(args.model).to(args.device)
    model.eval()
    transforms = (ChemicalSpeciesToAtomTypeMapper(model_type_names=TYPES), NeighborListTransform(r_max=R_MAX))

    frames = read(args.data, index=f":{args.limit}" if args.limit else ":")
    e_true, e_pred, natoms, f_true, f_pred, z, charge, used = [], [], [], [], [], [], [], []
    t0 = time.time()
    for i, atoms in enumerate(frames):
        q = int(round(float(atoms.info.get("charge", atoms.info.get("total_charge", 0)))))
        qin = q if args.charge_override is None else args.charge_override
        a = atoms.copy()
        a.info = {"charge": qin}
        d = from_ase(a, include_keys=["charge"])
        for t in transforms:
            d = t(d)
        d = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in d.items()}
        out = model(d)
        e_pred.append(float(out[AtomicDataDict.TOTAL_ENERGY_KEY].detach().reshape(-1)[0]))
        f_pred.append(out[AtomicDataDict.FORCE_KEY].detach().cpu().numpy().astype(np.float64))
        e_true.append(atoms.get_potential_energy())
        f_true.append(atoms.get_forces())
        natoms.append(len(atoms))
        z.append(atoms.get_atomic_numbers())
        charge.append(q)
        used.append(qin)
        if (i + 1) % 2000 == 0:
            print(f"{i + 1}/{len(frames)} frames, {time.time() - t0:.0f} s", flush=True)

    np.savez_compressed(
        args.out, kind="nequip019_charge_direct", model=os.path.abspath(args.model), data=os.path.abspath(args.data),
        e_true=np.array(e_true), e_pred=np.array(e_pred), natoms=np.array(natoms),
        f_true=np.concatenate(f_true), f_pred=np.concatenate(f_pred), z=np.concatenate(z),
        charge=np.array(charge), charge_given=np.array(used),
        labels=np.array([str(a.info.get("label", "")) for a in frames]),
    )
    fe = np.abs(np.concatenate(f_pred) - np.concatenate(f_true)).mean()
    print(f"{args.out}: {len(frames)} frames, {time.time() - t0:.0f} s, force MAE {fe:.4f} eV/A")


if __name__ == "__main__":
    main()
