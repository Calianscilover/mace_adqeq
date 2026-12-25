#!/usr/bin/env python3
"""Evaluate S3-R QEq without the short-range MACE potential."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from ase.io import read, write

from mace_adqeq import JAXQEqModel, QEqParameterPredictor


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", default="../STRU-2.pdb")
    parser.add_argument("--qeq-params", required=True)
    parser.add_argument("--qeq-config", required=True)
    parser.add_argument("--qeq-mace-model", help="Frozen MACE used to train the QEq readout")
    parser.add_argument("--mace-device", default="cuda")
    parser.add_argument("--mace-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--dipole-axis", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--bulk", action="store_true", help="Disable slab dipole correction")
    parser.add_argument("--total-charge", type=float, required=True)
    parser.add_argument("--report-first", type=int, default=93)
    parser.add_argument("--output", default="qeq_singlepoint.extxyz")
    return parser.parse_args()


def main():
    args = parse_args()
    atoms = read(args.structure)
    predictor = QEqParameterPredictor(
        args.qeq_params,
        args.qeq_config,
        mace_model_path=args.qeq_mace_model,
        mace_device=args.mace_device,
        mace_default_dtype=args.mace_dtype,
    )
    config = predictor.config["qeq"]
    model = JAXQEqModel(
        cutoff=config["cutoff"],
        pme_grid=config["pme_grid"],
        jitter=config["jitter"],
        solver_mode="matrix",
        const_potential=False,
        dipole_axis=args.dipole_axis,
        use_dipole_correction=not args.bulk,
    )
    result = model.calculate(atoms, predictor=predictor, total_charge=args.total_charge)

    atoms.arrays["qeq_charges"] = result.charges
    atoms.arrays["qeq_forces"] = result.forces
    atoms.arrays["qeq_chi"] = result.chi
    atoms.arrays["qeq_hardness"] = result.hardness
    atoms.arrays["qeq_eta"] = result.eta
    atoms.info["qeq_energy"] = result.energy
    atoms.info["total_charge"] = args.total_charge
    write(Path(args.output), atoms, format="extxyz")

    count = min(max(args.report_first, 0), len(atoms))
    first = result.charges[:count]
    negative_indices = np.flatnonzero(first < 0.0) + 1
    print(f"qeq_energy_eV={result.energy:.12g}")
    print(f"charge_sum_e={result.charges.sum():.12g}")
    print(f"charge_min_e={result.charges.min():.12g}")
    print(f"charge_max_e={result.charges.max():.12g}")
    print(f"first_group_size={count}")
    print(f"first_group_negative_count={len(negative_indices)}")
    print("first_group_negative_indices_1based=" + ",".join(map(str, negative_indices)))
    print(f"output={Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
