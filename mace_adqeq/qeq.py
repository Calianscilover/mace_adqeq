from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Sequence

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import freud
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import torch
from dmff.admp.pme import energy_pme
from dmff.admp.recip import Ck_1, generate_pme_recip
from dmff.utils import pair_buffer_scales, regularize_pairs
from e3nn import o3
from flax import linen as nn, serialization
from jax.scipy.linalg import lu_factor, lu_solve
from jax.scipy.special import erfc
from mace.calculators.mace import MACECalculator
from mace.modules.utils import extract_invariant

try:
    from jaxopt import LBFGS
except ModuleNotFoundError as exc:
    if exc.name != "jaxopt":
        raise
    LBFGS = None

if __package__:
    from .const_potential import determine_chi
else:
    from const_potential import determine_chi


HEADS = ("chi", "hardness", "eta")
CHI_RANGE = 2.0
LOG_RANGE = 0.15
COULOMB = 1389.35455846  # kJ/mol Å/e²
KJ_PER_EV = 96.4869  # kJ/mol per eV, as used in training


@dataclass(frozen=True)
class QEqParameters:
    chi: Any
    hardness: Any
    eta: Any


@dataclass(frozen=True)
class QEqResult:
    energy: float
    forces: np.ndarray
    charges: np.ndarray
    chi: np.ndarray
    hardness: np.ndarray
    eta: np.ndarray


@dataclass(frozen=True)
class MACEEmbeddingContext:
    features: Any
    positions: Any


class MACEEmbedding:
    def __init__(self, model_path, *, device="cpu", default_dtype="", num_layers=2):
        self.feature_dtype = np.dtype(default_dtype or "float32")
        self.calculator = MACECalculator(
            model_paths=str(Path(model_path).expanduser().resolve()),
            device=device,
            default_dtype=default_dtype,
            model_type="MACE",
        )

        self.model = self.calculator.models[0]
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.num_layers = num_layers
        irreps_out = o3.Irreps(str(self.model.products[0].linear.irreps_out))
        self.l_max = irreps_out.lmax
        self.num_invariant_features = irreps_out.dim // (self.l_max + 1) ** 2

    def _batch_for_atoms(self, atoms):
        batch = self.calculator._atoms_to_batch(atoms)
        model_dtype = next(self.model.parameters()).dtype
        for key in batch.keys() if callable(batch.keys) else batch.keys:
            value = batch[key]
            if torch.is_tensor(value) and torch.is_floating_point(value):
                batch[key] = value.to(dtype=model_dtype)
        return batch

    def _invariant_features(self, atoms):
        batch = self._batch_for_atoms(atoms)
        batch_dict = batch.to_dict()
        output = self.model(batch_dict, compute_force=False)
        features = extract_invariant(
            output["node_feats"],
            num_layers=self.num_layers,
            num_features=self.num_invariant_features,
            l_max=self.l_max,
        )
        features = features[: len(atoms)]
        return features, batch_dict["positions"]

    def features(self, atoms) -> np.ndarray:
        with torch.no_grad():
            features, _ = self._invariant_features(atoms)
        return np.asarray(features.detach().cpu(), dtype=self.feature_dtype)

    @torch.enable_grad()
    def features_with_context(self, atoms):
        features, positions = self._invariant_features(atoms)
        descriptor = np.asarray(features.detach().cpu(), dtype=self.feature_dtype)
        return descriptor, MACEEmbeddingContext(features=features, positions=positions)

    @staticmethod
    def position_vjp(context: MACEEmbeddingContext, grad_features) -> np.ndarray:
        cotangent = torch.as_tensor(
            np.array(grad_features, copy=True),
            dtype=context.features.dtype,
            device=context.features.device,
        )
        grad_positions = torch.autograd.grad(
            outputs=context.features,
            inputs=context.positions,
            grad_outputs=cotangent,
            retain_graph=False,
            create_graph=False,
        )[0]
        return grad_positions.detach().cpu().numpy()


class QEqMultiHeadMLP(nn.Module):
    hidden_dim: int = 64
    num_hidden_layers: int = 2

    @nn.compact
    def __call__(self, x):
        def trunk(name):
            h = x
            for i in range(self.num_hidden_layers):
                h = nn.silu(nn.Dense(self.hidden_dim, name=f"{name}_dense_{i}")(h))
            return h

        h_chi = trunk("chi_trunk")
        h_j_eta = trunk("j_eta_trunk")

        raw = {}
        for key in HEADS:
            h = h_chi if key == "chi" else h_j_eta
            head = nn.Dense(1, kernel_init=nn.initializers.zeros, name=f"{key}_head")(h)
            skip = nn.Dense(1, kernel_init=nn.initializers.zeros, use_bias=False, name=f"{key}_skip")(x)
            raw[f"delta_{key}_raw"] = (head + skip).squeeze(-1)
        return raw


def predict_qeq_parameters(model, params, features, chi_base, hardness_base, eta_base):
    """The exported elemental chi already includes the fitted offset."""
    raw = model.apply({"params": params}, features)
    u = CHI_RANGE * jnp.tanh(raw["delta_chi_raw"])
    dc = u - jnp.mean(u)
    dj = LOG_RANGE * jnp.tanh(raw["delta_hardness_raw"])
    de = LOG_RANGE * jnp.tanh(raw["delta_eta_raw"])
    return dict(
        chi=chi_base + dc,
        hardness=hardness_base * jnp.exp(dj),
        eta=eta_base * jnp.exp(de),
        delta_chi=dc,
        delta_log_hardness=dj,
        delta_log_eta=de,
    )


def _validate_config(config):
    """Check the fixed readout and output scales used at inference."""
    if config["model"].get("readout_layout") != "split":
        raise ValueError("Expected model.readout_layout = 'split'")
    p = config["parameterization"]
    ranges = (p["chi_range"], p["hardness_log_range"], p["eta_log_range"])
    if ranges != (CHI_RANGE, LOG_RANGE, LOG_RANGE) or not p["chi_centered_per_structure"]:
        raise ValueError("Incompatible QEq output scales or chi centering")


class QEqParameterPredictor:
    """Two MACE layers, standardized features and two 64 × 64 SiLU trunks."""

    def __init__(
        self,
        params_path,
        config_path,
        *,
        mace_model_path=None,
        mace_device=None,
        mace_default_dtype="float32",
        mace_num_layers=None,
    ):
        self.dtype = np.dtype(mace_default_dtype or "float32")
        path = Path(config_path).expanduser().resolve()
        self.config = json.loads(path.read_text(encoding="utf-8"))
        _validate_config(self.config)
        f = self.config["features"]
        self.feature_mean = jnp.asarray(f["feature_mean"], dtype=self.dtype)
        self.feature_std = jnp.asarray(f["feature_std"], dtype=self.dtype)
        self.chi_baseline, self.hardness_baseline, self.eta_baseline = (
            self.config["element_baselines"][k] for k in HEADS
        )
        self.model = QEqMultiHeadMLP()
        restored = serialization.msgpack_restore(Path(params_path).expanduser().read_bytes())
        self.params = jax.tree_util.tree_map(lambda v: jnp.asarray(v, dtype=self.dtype), restored)
        model_path = Path(mace_model_path or f["model_path"]).expanduser()
        if mace_model_path is None and not model_path.is_absolute():
            model_path = path.parent / model_path
        self.embedding = MACEEmbedding(
            model_path,
            device=mace_device or ("cuda" if torch.cuda.is_available() else "cpu"),
            default_dtype=self.dtype.name,
            num_layers=f["num_layers"] if mace_num_layers is None else mace_num_layers,
        )

    def build_features(self, atoms):
        return self.embedding.features(atoms)

    def normalize_features(self, features):
        return (jnp.asarray(features, dtype=self.dtype) - self.feature_mean) / self.feature_std

    def parameters_from_features(self, features, symbols):
        z = self.normalize_features(features)
        bases = [
            jnp.asarray([b[s] for s in symbols], dtype=self.dtype)
            for b in (self.chi_baseline, self.hardness_baseline, self.eta_baseline)
        ]
        par = predict_qeq_parameters(self.model, self.params, z, *bases)
        return tuple(par[k] for k in HEADS)

    def predict(self, atoms):
        symbols = atoms.get_chemical_symbols()
        x = self.embedding.features(atoms)
        return QEqParameters(*self.parameters_from_features(x, symbols))

    def predict_with_derivatives(self, atoms):
        symbols = atoms.get_chemical_symbols()
        x, ctx = self.embedding.features_with_context(atoms)
        values, pullback = jax.vjp(
            lambda h: self.parameters_from_features(h, symbols), jnp.asarray(x, dtype=self.dtype)
        )
        return QEqParameters(*values), ctx, pullback

    def position_vjp(self, context, grad_features):
        return self.embedding.position_vjp(context, grad_features)


def _pairs(box, positions, cutoff, capacity):
    """DMFF pair rows are [i, j, covalent-scale index], padded as in training."""
    query = freud.locality.AABBQuery(freud.box.Box.from_matrix(box), positions)
    nl = query.query(positions, dict(r_max=cutoff, exclude_ii=True)).toNeighborList()
    ij = np.asarray(nl[:], dtype=np.int32)[:, :2]
    ij = ij[ij[:, 0] < ij[:, 1]]
    if capacity and len(ij) > capacity:
        raise ValueError(f"Need {len(ij)} pairs, max_pairs={capacity}")
    pairs = np.zeros((capacity or len(ij), 3), np.int32)
    pairs[: len(ij), :2] = ij
    pairs[len(ij) :, :2] = len(positions)
    pairs = jnp.asarray(pairs)
    return pairs.at[:, :2].set(regularize_pairs(pairs[:, :2]))


@jax.jit
def ds_pairs(positions, box, pairs):
    pos1 = positions[pairs[:, 0].astype(int)]
    pos2 = positions[pairs[:, 1].astype(int)]
    box_inv = jnp.linalg.inv(box)
    displacement = (pos1 - pos2).dot(box_inv)
    displacement -= jnp.floor(displacement + 0.5)
    displacement = displacement.dot(box)
    return jnp.linalg.norm(displacement, axis=1)


def _energy_fn(kappa, grid, axis):
    """The same DMFF PME units, Gaussian shielding and slab term as training."""
    k1, k2, k3 = grid
    recip = generate_pme_recip(
        Ck_fn=Ck_1, kappa=kappa / 10.0, gamma=False, pme_order=6, K1=k1, K2=k2, K3=k3, lmax=0
    )

    @jax.jit
    def energy(charges, positions, box, pairs, eta, chi, hardness):
        # Preserve the unit conversion order used by the reference PME wrapper.
        pme = energy_pme(
            (positions / 10.0) * 10.0,
            (box / 10.0) * 10.0,
            pairs,
            charges[:, None],
            None,
            None,
            None,
            jnp.ones(6, dtype=positions.dtype),
            None,
            None,
            None,
            recip,
            kappa / 10.0,
            k1,
            k2,
            k3,
            0,
            False,
        )
        i, j = pairs[:, 0], pairs[:, 1]
        r = ds_pairs(positions, box, pairs)
        width = jnp.sqrt(eta[i] ** 2 + eta[j] ** 2)
        screened = (
            charges[i]
            * charges[j]
            * erfc(r / (jnp.sqrt(2.0) * width))
            * COULOMB
            / r
            * pair_buffer_scales(pairs)
        )
        self_energy = charges**2 * COULOMB / (2.0 * jnp.sqrt(jnp.pi) * eta)
        onsite = (chi * charges + 0.5 * hardness * charges * charges) * KJ_PER_EV
        total = pme + (-jnp.sum(screened) + jnp.sum(self_energy)) + jnp.sum(onsite)
        if axis is not None:
            moment = jnp.sum(charges * positions[:, axis])
            total += 2.0 * jnp.pi / jnp.linalg.det(box) * COULOMB * moment**2
        return total / KJ_PER_EV

    return energy


def constrained_energy(energy_fn):
    def energy(charges, total_charge, *energy_args):
        shifted = charges + (total_charge - jnp.sum(charges)) / charges.shape[0]
        return energy_fn(shifted, *energy_args)

    return energy


def generate_solve_q_pg(energy_fn, tol=1.0e-3, maxiter=500):
    if LBFGS is None:
        raise ModuleNotFoundError("Install jaxopt to use L-BFGS")
    solver = LBFGS(
        fun=jax.value_and_grad(constrained_energy(energy_fn), argnums=0),
        value_and_grad=True,
        tol=tol,
        maxiter=maxiter,
        implicit_diff=False,
    )

    def solve_q_pg(charges, positions, box, pairs, eta, chi, hardness, return_state=False):
        total_charge = jnp.sum(charges)
        result = solver.run(charges, total_charge, positions, box, pairs, eta, chi, hardness)
        optimized_charges = result.params
        optimized_charges += (total_charge - jnp.sum(optimized_charges)) / optimized_charges.shape[0]
        if return_state:
            return optimized_charges, result.state
        return optimized_charges

    return solve_q_pg


def charge_expansion_point(n_atoms, dtype):
    # Second derivatives must be taken away from q = 0: there every PME structure factor S(k)
    # vanishes and autodiff of |S(k)|^2 returns zero curvature for the reciprocal-space term.
    expansion = jax.random.normal(jax.random.PRNGKey(0), (n_atoms,), dtype=dtype)
    return 0.1 * (expansion - jnp.mean(expansion))


def concrete_float(value):
    """float(value), or None when value is an abstract tracer inside jax.grad/jit."""
    try:
        return float(value)
    except jax.errors.ConcretizationTypeError:
        return None


class CGState(NamedTuple):
    iter_num: Any
    error: Any


def generate_solve_q_cg(energy_fn, tol=1.0e-3, maxiter=200, patience=10):
    grad_q = jax.grad(constrained_energy(energy_fn), argnums=0)
    self_coulomb = COULOMB / KJ_PER_EV

    @jax.jit
    def solve(charges, positions, box, pairs, eta, chi, hardness):
        args = (jnp.sum(charges), positions, box, pairs, eta, chi, hardness)
        expansion = charge_expansion_point(charges.shape[0], charges.dtype)

        def residual_of(q):
            return -grad_q(q, *args)

        def hvp(direction):
            return jax.jvp(lambda q: grad_q(q, *args), (expansion,), (direction,))[1]

        # Onsite hardness plus the Gaussian self-interaction of get_Energy_Correction.
        inverse_diagonal = 1.0 / (hardness + self_coulomb / (jnp.sqrt(jnp.pi) * eta))
        inverse_diagonal_sum = jnp.sum(inverse_diagonal)

        def precondition(r):
            z = inverse_diagonal * r
            return z - inverse_diagonal * jnp.sum(z) / inverse_diagonal_sum

        def error_of(r):
            return jnp.linalg.norm(r - jnp.mean(r))

        zero = jnp.asarray(0, dtype=jnp.int32)
        r = residual_of(charges)
        z = precondition(r)
        error = error_of(r)
        init = (zero, charges, r, z, z, error, error, zero)

        def cond(carry):
            k, _, _, _, _, error, _, stalled = carry
            return (k < maxiter) & (error > tol) & (stalled < patience)

        def body(carry):
            k, q, r, z, d, _, best, stalled = carry
            curvature = jnp.dot(d, hvp(d))
            rz = jnp.dot(r, z)
            alpha = jnp.where(curvature > 0.0, rz / jnp.where(curvature > 0.0, curvature, 1.0), 0.0)
            q = q + alpha * d
            r_new = residual_of(q)
            z_new = precondition(r_new)
            beta = jnp.maximum(0.0, jnp.dot(z_new, r_new - r) / jnp.where(rz > 0.0, rz, 1.0))
            d = z_new + beta * d
            d = d - jnp.mean(d)
            error = error_of(r_new)
            stalled = jnp.where(error < best, zero, stalled + 1)
            return (k + 1, q, r_new, z_new, d, error, jnp.minimum(best, error), stalled)

        k, q, _, _, _, error, _, _ = jax.lax.while_loop(cond, body, init)
        return q, CGState(iter_num=k, error=error)

    def solve_q_cg(charges, positions, box, pairs, eta, chi, hardness, return_state=False):
        total_charge = jnp.sum(charges)
        optimized_charges, state = solve(charges, positions, box, pairs, eta, chi, hardness)
        optimized_charges += (total_charge - jnp.sum(optimized_charges)) / optimized_charges.shape[0]
        if return_state:
            return optimized_charges, state
        return optimized_charges

    return solve_q_cg


class JAXQEqModel:
    """Use matrix for independent frames and hybrid for consecutive MD steps.

    const_potential applies the existing electrode chi offsets at fixed total
    charge. Pass False explicitly for unbiased labels, as in qeq_extract_new.
    """

    def __init__(
        self,
        *,
        cutoff: float = 6.0,
        pme_grid: Sequence[int] = (36, 40, 90),
        kappa: float = 4.3804348,
        dipole_axis: int | None = 2,
        use_dipole_correction: bool = True,
        jitter: float = 1.0e-8,
        dtype: str = "float64",
        max_pairs: int = 0,
        solver_mode: str = "hybrid",
        pg_method: str = "cg",
        pg_tolerance: float = 1.0e-3,
        pg_max_iterations: int = 200,
        matrix_tolerance: float = 1.0e-2,
        matrix_max_iterations: int = 10,
        const_potential: bool = True,
        potential_options: dict | None = None,
    ):
        self.cutoff = float(cutoff)
        self.max_pairs = int(max_pairs)
        self.dipole_axis = None if dipole_axis is None else int(dipole_axis)
        self.use_dipole_correction = bool(use_dipole_correction) and (self.dipole_axis is not None)
        self.solver_mode = str(solver_mode).lower()
        self.pg_method = str(pg_method).lower()
        self.pg_tolerance = float(pg_tolerance)
        self.pg_max_iterations = int(pg_max_iterations)
        self.matrix_tolerance = float(matrix_tolerance)
        self.matrix_max_iterations = int(matrix_max_iterations)
        self.jitter = float(jitter)
        self.const_potential = bool(const_potential)
        self.potential_options = dict(potential_options or {})
        if self.max_pairs < 0 or self.cutoff <= 0 or self.jitter < 0:
            raise ValueError("Invalid pair capacity, cutoff or jitter")
        if (
            min(self.pg_tolerance, self.matrix_tolerance) <= 0
            or min(self.pg_max_iterations, self.matrix_max_iterations) < 1
        ):
            raise ValueError("Solver tolerances and iteration limits must be positive")
        self.np_dtype = np.dtype(dtype)
        if self.np_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be 'float32' or 'float64', got {dtype!r}")
        self.jax_dtype = jnp.dtype(self.np_dtype)

        if self.solver_mode not in {"matrix", "hybrid"}:
            raise ValueError("solver_mode must be either 'matrix' or 'hybrid'")
        if self.pg_method not in {"lbfgs", "cg"}:
            raise ValueError("pg_method must be either 'lbfgs' or 'cg'")

        grid = tuple(int(value) for value in pme_grid)
        self.energy_fn = _energy_fn(
            float(kappa), grid, self.dipole_axis if self.use_dipole_correction else None
        )
        generate_solver = generate_solve_q_cg if self.pg_method == "cg" else generate_solve_q_pg
        self.solve_q_pg = generate_solver(
            self.energy_fn, tol=self.pg_tolerance, maxiter=self.pg_max_iterations
        )
        self.charge_list: list[float] = []
        self.last_charge_solver: str | None = None
        self.last_matrix_residual: float | None = None
        self.last_pg_iterations: int | None = None
        self.last_pg_error: float | None = None
        self.charge_symbols: tuple[str, ...] | None = None
        self.charge_total: float | None = None

    def neighbor_pairs(self, positions: np.ndarray, box: np.ndarray):
        return _pairs(box, positions, self.cutoff, self.max_pairs)

    def reset_charge_state(self):
        self.charge_list.clear()
        self.last_charge_solver = None
        self.last_matrix_residual = None
        self.last_pg_iterations = None
        self.last_pg_error = None
        self.charge_symbols = None
        self.charge_total = None

    def has_compatible_charge_state(
        self,
        symbols: Sequence[str],
        total_charge: float,
    ):
        return (
            len(self.charge_list) == len(symbols)
            and self.charge_symbols == tuple(symbols)
            and self.charge_total is not None
            and abs(self.charge_total - total_charge) <= 1.0e-8
        )

    def solve_charges_matrix(self, total_charge, positions, box, pairs, eta, chi, hardness):

        n_atoms = positions.shape[0]
        dtype = positions.dtype

        def energy_for_q(q):
            return self.energy_fn(q, positions, box, pairs, eta, chi, hardness)

        grad_for_q = jax.grad(energy_for_q)

        # E(q) is quadratic, so its Hessian is constant; see charge_expansion_point for why it is not taken at q = 0.
        qeq_matrix = jax.hessian(energy_for_q)(charge_expansion_point(n_atoms, dtype))
        qeq_matrix = 0.5 * (qeq_matrix + qeq_matrix.T)
        qeq_matrix += self.jitter * jnp.eye(n_atoms, dtype=dtype)
        ones = jnp.ones((n_atoms, 1), dtype=dtype)
        kkt_matrix = jnp.block([[qeq_matrix, ones], [ones.T, jnp.zeros((1, 1), dtype=dtype)]])
        kkt_factor = lu_factor(kkt_matrix)
        zero = jnp.zeros((1,), dtype=dtype)

        def projected_residual(gradient):
            return jnp.max(jnp.abs(gradient - jnp.mean(gradient)))

        charges = jnp.full(n_atoms, total_charge / n_atoms, dtype=dtype)
        gradient = grad_for_q(charges)
        residual = projected_residual(gradient)
        for _ in range(self.matrix_max_iterations):
            residual_value = concrete_float(residual)
            if residual_value is not None and residual_value <= self.matrix_tolerance:
                break
            step = lu_solve(kkt_factor, jnp.concatenate((-gradient, zero)))[:n_atoms]
            if residual_value is None:
                step = jnp.where(residual > self.matrix_tolerance, step, jnp.zeros_like(step))
            charges = charges + step
            gradient = grad_for_q(charges)
            residual = projected_residual(gradient)
        charges += (total_charge - jnp.sum(charges)) / n_atoms

        residual_value = concrete_float(residual)
        if residual_value is None:
            return charges
        if residual_value > self.matrix_tolerance:
            warnings.warn(
                f"matrix charge solver did not reach tolerance: max projected gradient "
                f"{residual_value:.3e} > {self.matrix_tolerance:.3e} eV/e",
                RuntimeWarning,
            )
        self.last_matrix_residual = residual_value
        return charges

    def solve_charges(self, total_charge, symbols, positions, box, pairs, eta, chi, hardness):
        use_projected_gradient = self.solver_mode == "hybrid" and self.has_compatible_charge_state(
            symbols, total_charge
        )
        if not use_projected_gradient:
            charges = self.solve_charges_matrix(total_charge, positions, box, pairs, eta, chi, hardness)
            return charges, "matrix", None, None

        initial_charges = jnp.asarray(self.charge_list, dtype=positions.dtype)
        charges, state = self.solve_q_pg(
            initial_charges, positions, box, pairs, eta, chi, hardness, return_state=True
        )
        iterations = int(np.asarray(state.iter_num))
        error = float(np.asarray(state.error))
        acceptable_error = max(10.0 * self.pg_tolerance, 1.0e-5)
        if (
            not np.isfinite(error)
            or error > acceptable_error
            or not np.isfinite(np.asarray(charges)).all()
        ):
            charges = self.solve_charges_matrix(total_charge, positions, box, pairs, eta, chi, hardness)
            return charges, "matrix_fallback", iterations, error
        self.last_matrix_residual = None
        return charges, "projected_gradient", iterations, error

    def update_charge_state(
        self,
        charges: np.ndarray,
        symbols: Sequence[str],
        total_charge: float,
        solver: str,
        pg_iterations: int | None,
        pg_error: float | None,
    ):
        self.charge_list[:] = np.asarray(charges, dtype=float).tolist()
        self.charge_symbols = tuple(symbols)
        self.charge_total = float(total_charge)
        self.last_charge_solver = solver
        self.last_pg_iterations = pg_iterations
        self.last_pg_error = pg_error

    def calculate(
        self,
        atoms,
        chi=None,
        hardness=None,
        eta=None,
        total_charge=0.0,
        predictor=None,
        compute_forces=True,
    ):
        symbols = atoms.get_chemical_symbols()
        positions_np = np.asarray(atoms.get_positions(), dtype=self.np_dtype)
        box_np = np.asarray(atoms.get_cell(), dtype=self.np_dtype)
        if (
            not len(symbols)
            or not np.isfinite(positions_np).all()
            or not np.isfinite(box_np).all()
            or np.linalg.det(box_np) <= 0
        ):
            raise ValueError("Need finite coordinates and a right-handed periodic cell")
        positions = jnp.asarray(positions_np, dtype=self.jax_dtype)
        box = jnp.asarray(box_np, dtype=self.jax_dtype)
        pairs = self.neighbor_pairs(positions_np, box_np)
        parameter_pullback = None
        embedding_context = None
        if predictor is not None:
            if any(value is not None for value in (chi, hardness, eta)):
                raise ValueError("Pass either predictor or chi/hardness/eta, not both")
            if compute_forces:
                parameters, embedding_context, parameter_pullback = predictor.predict_with_derivatives(
                    atoms
                )
            else:
                parameters = predictor.predict(atoms)
            chi = parameters.chi
            hardness = parameters.hardness
            eta = parameters.eta
            parameter_dtype = parameters.chi.dtype
        elif any(value is None for value in (chi, hardness, eta)):
            raise ValueError("chi, hardness and eta are required without predictor")
        chi = self.parameter_array("chi", chi, len(atoms))
        if self.const_potential:
            # Bias is additive, so d(chi+bias)/dchi is one for fixed electrode membership.
            chi = determine_chi(
                box_np, positions_np, symbols, np.asarray(chi), **self.potential_options
            )[0]
            chi = jnp.asarray(chi, dtype=self.jax_dtype)
        hardness = self.parameter_array("hardness", hardness, len(atoms))
        eta = self.parameter_array("eta", eta, len(atoms))
        charges, solver, pg_iterations, pg_error = self.solve_charges(
            float(total_charge), symbols, positions, box, pairs, eta, chi, hardness
        )

        if not compute_forces:
            energy = self.energy_fn(charges, positions, box, pairs, eta, chi, hardness)
            forces = jnp.zeros_like(positions)
        elif parameter_pullback is None:
            energy, grad_positions = jax.value_and_grad(self.energy_fn, argnums=1)(
                charges, positions, box, pairs, eta, chi, hardness
            )
            forces = -grad_positions
        else:
            # Include the position response of all three S3-R outputs.
            energy, gradients = jax.value_and_grad(self.energy_fn, argnums=(1, 4, 5, 6))(
                charges, positions, box, pairs, eta, chi, hardness
            )
            grad_positions, grad_eta, grad_chi, grad_hardness = gradients
            # Keep energy derivatives in solver precision. Cast only the readout
            # cotangents, then promote the coordinate response before adding forces.
            (grad_features,) = parameter_pullback(
                tuple(
                    gradient.astype(parameter_dtype) for gradient in (grad_chi, grad_hardness, grad_eta)
                )
            )
            grad_parameter_response = jnp.asarray(
                predictor.position_vjp(embedding_context, grad_features),
                dtype=positions.dtype,
            )
            forces = -(grad_positions + grad_parameter_response)

        result = QEqResult(
            energy=float(np.asarray(energy)),
            forces=np.asarray(forces, dtype=float),
            charges=np.asarray(charges, dtype=float),
            chi=np.asarray(chi, dtype=float),
            hardness=np.asarray(hardness, dtype=float),
            eta=np.asarray(eta, dtype=float),
        )

        charge_tol = 1e-7 if self.np_dtype == np.float64 else 1e-4
        if (
            not np.isfinite(result.energy)
            or not np.isfinite(result.forces).all()
            or not np.isfinite(result.charges).all()
            or abs(result.charges.sum() - total_charge) > charge_tol
        ):
            raise RuntimeError("Non-finite QEq result or charge constraint violated")
        self.update_charge_state(
            result.charges,
            symbols,
            float(total_charge),
            solver,
            pg_iterations,
            pg_error,
        )
        return result

    def parameter_array(self, name: str, values, n_atoms: int):
        array = jnp.asarray(values, dtype=self.jax_dtype)
        if array.shape != (n_atoms,):
            raise ValueError(f"{name} shape is {array.shape}, expected {(n_atoms,)}")
        return array
