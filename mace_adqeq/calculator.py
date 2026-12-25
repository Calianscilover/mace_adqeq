from __future__ import annotations

from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from mace.calculators import MACECalculator

from .qeq import JAXQEqModel, QEqParameterPredictor


class MACEJAXQEqCalculator(Calculator):

    name = "MACEJAXQEq"
    implemented_properties = [
        "energy",
        "free_energy",
        "forces",
        "charges",
        "partial_charges",
        "short_range_energy",
        "long_range_energy",
        "short_range_forces",
        "long_range_forces",
        "chi",
        "hardness",
        "eta",
    ]

    def __init__(
        self,
        mace_model_path: str | Path,
        qeq_params_path: str | Path,
        qeq_config_path: str | Path,
        *,
        qeq_mace_model_path: str | Path | None = None,
        mace_device: str = "cuda",
        mace_default_dtype: str = "float32",
        mace_compile_mode=None,
        total_charge_key: str = "total_charge",
        default_total_charge: float | None = None,
        qeq_options: dict | None = None,
        const_potential: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.total_charge_key = total_charge_key

        self.mace_calculator = MACECalculator(
            model_paths=str(Path(mace_model_path).expanduser().resolve()),
            device=mace_device,
            default_dtype=mace_default_dtype,
            compile_mode=mace_compile_mode,
        )
        self.parameter_predictor = QEqParameterPredictor(
            params_path=qeq_params_path,
            mace_model_path=qeq_mace_model_path,
            config_path=qeq_config_path,
            mace_device=mace_device,
            mace_default_dtype=mace_default_dtype,
        )
        qeq_config = self.parameter_predictor.config["qeq"]

        self.default_total_charge = (
            qeq_config.get("total_charge") if default_total_charge is None else default_total_charge
        )
        model_options = {
            "cutoff": float(qeq_config["cutoff"]),
            "pme_grid": tuple(qeq_config["pme_grid"]),
            "jitter": float(qeq_config["jitter"]),
            "max_pairs": 30000,
            "solver_mode": "hybrid",
            "pg_method": "cg",
            "dtype": "float64",
            "const_potential": const_potential,
        }
        model_options.update(qeq_options or {})
        self.const_potential = bool(model_options["const_potential"])
        self.qeq_model = JAXQEqModel(**model_options)

    def reset_charge_state(self) -> None:
        self.qeq_model.reset_charge_state()
        self.reset()  # Also invalidate ASE results at unchanged positions.

    def _get_total_charge(self, atoms) -> float:
        if self.total_charge_key in atoms.info:
            return float(atoms.info[self.total_charge_key])
        if self.default_total_charge is not None:
            return float(self.default_total_charge)
        raise ValueError(
            f"Missing atoms.info[{self.total_charge_key!r}]; set it or "
            "provide default_total_charge"
        )

    def check_state(self, atoms, tol=1e-15):
        changes = super().check_state(atoms, tol=tol)
        # ASE does not track changes to atoms.info.
        if self.atoms is not None and (
            self._get_total_charge(atoms) != self._get_total_charge(self.atoms)
        ):
            changes.append("total_charge")
        return changes

    def calculate(self, atoms=None, properties=None, system_changes=all_changes) -> None:
        super().calculate(atoms, properties, system_changes)
        total_charge = self._get_total_charge(atoms)

        self.mace_calculator.calculate(
            atoms,
            properties=["energy", "forces"],
            system_changes=system_changes,
        )
        mace_results = self.mace_calculator.results
        mace_energy = float(mace_results["energy"])
        mace_forces = np.asarray(mace_results["forces"], dtype=float)

        qeq_result = self.qeq_model.calculate(
            atoms,
            predictor=self.parameter_predictor,
            total_charge=total_charge,
            compute_forces=True,
        )
        qeq_energy = float(qeq_result.energy)
        qeq_forces = np.asarray(qeq_result.forces, dtype=float)

        expected_force_shape = (len(atoms), 3)
        if mace_forces.shape != expected_force_shape:
            raise ValueError(
                f"MACE force shape is {mace_forces.shape}, expected {expected_force_shape}"
            )
        if qeq_forces.shape != expected_force_shape:
            raise ValueError(
                f"QEq force shape is {qeq_forces.shape}, expected {expected_force_shape}"
            )

        total_energy = mace_energy + qeq_energy
        total_forces = mace_forces + qeq_forces
        charges = np.asarray(qeq_result.charges, dtype=float)

        self.results = {
            "energy": total_energy,
            "free_energy": total_energy,
            "forces": total_forces,
            "charges": charges,
            "partial_charges": charges,
            "short_range_energy": mace_energy,
            "long_range_energy": qeq_energy,
            "short_range_forces": mace_forces,
            "long_range_forces": qeq_forces,
            "chi": np.asarray(qeq_result.chi, dtype=float),
            "hardness": np.asarray(qeq_result.hardness, dtype=float),
            "eta": np.asarray(qeq_result.eta, dtype=float),
            "qeq_solver": getattr(self.qeq_model, "last_charge_solver", None),
            "qeq_pg_iterations": getattr(self.qeq_model, "last_pg_iterations", None),
            "qeq_pg_error": getattr(self.qeq_model, "last_pg_error", None),
        }
