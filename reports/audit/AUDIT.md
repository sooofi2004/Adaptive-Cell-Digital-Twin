# Forensic audit of the original PI-DeepONet implementation

Reference: `parsa-rahbari-82/PI-DeepONet`, commit `d89460f5`, notebook
`PI_DeepONet_DR.ipynb` (13 cells). Cell numbers below count all cells from 0.
The repository has no licence file, so no code or notebook text was copied into
this project; the methods are reimplemented from their equations.

Evidence files in this folder:

- `original_reproduction_log.txt`: code cells 0–10 run verbatim (jax 0.12.1,
  CPU, 100 iterations, experiment 3), followed by diagnostics written for this audit.
- `mdck_inspection.json`: data layout and geometry checks produced by
  `scripts/inspect_mdck.py`.

## Summary

The published pipeline does not learn a function-to-function operator and
cannot forecast. The branch network receives the density at the query point,
which is also the training target, so the trained network is close to the
identity on its branch input (correlation 0.9966 between prediction and branch
input). Its reported relative L2 error (6.9 % in our rerun; 8.95 % in the saved
notebook output) is worse than the trivial identity `s = u`, which scores 0.
When the branch is fed what a forecaster would actually have, the density at
an earlier time, the error for the second half of the experiment is 79.0 %,
indistinguishable from persistence (78.7 %).

The physics term is also wrong in four independent ways: the residual is
regressed onto the density instead of zero, log-parameters enter the residual
without being exponentiated (the growth rate used is r = −1.19), three of the
four PDE variants have sign errors or unidentifiable duplicate terms, and
dimensional coefficients are combined with min–max-normalised coordinates
without a chain rule. The reported parameter "estimates" moved less than 5 %
from their hard-coded initial values in 100 iterations and should not be
interpreted.

## Findings

Severity: **critical** (invalidates results), **major** (biases results or
blocks the intended use), **minor**.

### 1. `get_dataset` ignores its argument — major
Cell 5: `def get_dataset(experiment_idx)` reads the global `j` for the file
name, variable name and mesh path. Any loop over experiments silently loads
experiment `j` every time. The default `j = 3` is set at the top of cell 5.
*Fix:* `digital_twin.data.mdck.load_experiment(index, data_dir)`; regression
test `tests/test_mdck_loader.py::test_each_index_loads_its_own_file`.

### 2. Branch input is the target scalar — critical
Cells 2 and 7–10: `operator_net(params, u, x, y, t)` reshapes `u` to
`(-1, 1)` and feeds it to the branch; `select_boundary_conditions` and
`select_residual_points` return `u` as both input and target. The branch
therefore sees one number, the answer, per query point. Consequences, from the
rerun log:

| Test | Relative L2 |
|---|---|
| Branch fed the target `u(x,y,t)` (published protocol) | 6.93e-02 |
| Trivial identity `s = u`, no model | 0.0 |
| Second half of experiment, branch fed `u(x,y,0)` | 7.90e-01 |
| Persistence `u(x,y,0)` for the same points | 7.87e-01 |

With a fixed branch input the prediction varies across (x, y, t) with standard
deviation 0.035 (normalised units): the trunk contributes almost nothing.
*Fix:* a branch that encodes the whole current field (POD coefficients or
sensor values) plus parameters, and a trunk over (x, y, Δt):
`u(·, t_k+Δt) = G(u_k, θ; x, y, Δt)`.

### 3. PDE residual regressed onto the density — critical
Cell 2, `loss_res`: `np.mean((outputs.flatten() - pred)**2)` where `pred` is
the residual and `outputs` is the observed density (`s_res_train = u`, cell 7).
For a homogeneous PDE the target is zero. The rerun shows the effect: the mean
residual on test points is 0.147 against a mean density of 0.143, i.e. the
optimiser drives the residual towards the density.
*Fix:* `L_PDE = mean(R**2)`.

### 4. Log-parameters used without exponentiation — critical
Cell 2: parameters are initialised as `np.log(1300.0)` etc., and the tqdm
display and cell 11 print `np.exp(val)`, but `residual_net` uses
`pde_params['D0']`, `['r']`, `['K']` directly. Values actually used in the
residual at the end of the rerun: D0 = 7.13, r = −1.19 (a negative growth rate),
K = 7.85, alpha = 0.034, beta = 0.042.
*Fix:* `D, r, K = exp(phi)` inside the residual; positivity by construction;
test that recovers known parameters from manufactured data.

### 5. Residual signs and unidentifiable variants — critical
Cell 2, `residual_net`, against each variant's own comment:

| Variant | Stated PDE | Correct residual | Code |
|---|---|---|---|
| standard | `s_t = D0 Δs + r s(1−s/K)` | `s_t − D0Δs − r s(1−s/K)` | correct |
| porous | `… + eta Δs` | `… − eta Δs` | `+ eta Δs` (sign error) |
| richards | `… − gamma Δs` | `… + gamma Δs` | `− gamma Δs` (sign error) |
| generalized | `… + alpha s_xx + beta s_yy` | `… − alpha s_xx − beta s_yy` | `+ alpha s_xx + beta s_yy` (sign error) |

Independently of the signs, none of the three extensions is identifiable: the
"porous" and "richards" variants add a second linear Laplacian, so only
`D0 ± eta` (or `D0 ± gamma`) is determined; the "generalized" variant has three
coefficients for two observable directional diffusivities (`D0+alpha`,
`D0+beta`). The names are also misleading: porous-Fisher models use nonlinear
diffusion `∇·(D (s/K)^m ∇s)` and Richards growth modifies the reaction term
`r s (1 − (s/K)^γ)`. The saved output of cell 11 lists `eta` although cell 10
trains `generalized_fisher`, so the saved outputs come from an inconsistent
execution order.
*Fix:* start from Fisher–KPP only; add terms only after identifiability analysis.

### 6. Initial condition mislabelled as boundary condition — major
Cell 7 `select_boundary_conditions(..., 0)` selects points with `t == 0`; it is
an initial-condition data term. No spatial boundary condition is imposed
anywhere, and none is justified (see 11). Because selection happens after a
random 80/20 split, only about 80 % of the frame-0 pixels are used.
*Fix:* separate initial-condition, data, PDE and (if justified) boundary losses,
each logged.

### 7. Normalisation inconsistent and dimensionally invalid — critical
Cell 6: `preprocess_data` min–max scales train and test **separately**, each
with its own statistics, so the test transform depends on test data. All of
x, y, t and u are scaled to [0, 1], but the residual uses coefficients whose
initial values (D0 = 1300, r = 0.3, K = 2600) only make sense in physical units.
With x̃ = x/L, t̃ = t/T, ũ = u/U the Fisher–KPP equation becomes
`ũ_t̃ = (D T / L²) Δ̃ũ + r T ũ (1 − U ũ / K)`; omitting these factors makes the
fitted numbers meaningless. With ũ ≤ 1 and K ≈ 2600 the logistic factor is
`1 − ũ/2600 ≈ 1`, so K has no effect on the loss and is unidentifiable.
*Fix:* `digital_twin.physics` nondimensionalisation with scales fitted on
training data only, and tests comparing nondimensional and dimensional residuals.

### 8. Geometry mapping — verified, no error
Cell 5 maps experiments 1, 2, 5, 6 to circular and 3, 4, 7, 8 to triangular.
The data agree: the ratio of largest to smallest centroid–boundary distance of
the first frame is 1.10–1.13 for 1, 2, 5, 6 and 1.86–1.99 for 3, 4, 7, 8
(triangle ≈ 2). The loader re-derives geometry from the data and refuses a
mismatch.

### 9. Random pointwise split leaks the future — critical
Cell 6: `train_test_split(data, test_size=0.2)` over all (x, y, t) points.
Every test point has training neighbours one pixel and one frame away, so the
reported test error measures interpolation, not forecasting.
*Fix:* chronological splits within an experiment and leave-one-experiment-out
across experiments; forecasts use only frames revealed before the forecast origin.

### 10. Array layout — verified, with one caveat
`U_<k>` has shape (1 732 500, 1) = 77 × 150 × 150. A time-major, x-fastest
reading gives a smooth field (mean absolute neighbour difference 294 in frame
38 of experiment 3); the point-major reading gives 2103. The notebook's
`meshgrid(x, y)` with C-order `reshape(-1, 1)` produces the same x-fastest order,
so its coordinates match the data. Caveat: the 4380 µm extent and 20-minute
interval are constants of the notebook; the `MeshData/U_xy*.mat` files that
contain them are notebook outputs, not independent metadata. They could not be
checked against the Zenodo records (host unreachable from this environment).
Density values are consistent with cells mm⁻² (smallest positive value 293.2
= one cell per 0.00341 mm²) but the unit is likewise unverified.

### 11. Boundary assumptions — major for any corrected model
In circular experiments cells reach the image edge by the last frame (edge
pixels occupied: 18 %, 7 %, 13 % and 17 % for experiments 1, 2, 5, 6; 0–0.3 %
for the triangular ones). A no-flux or Dirichlet condition at the field-of-view
boundary is not physically justified.
*Fix:* forward simulations run on a padded domain and are evaluated inside the
field of view only; the operator imposes no boundary condition.

### 12. Training quality — major
Cell 10: 100 Adam iterations with batch size 1000 cover about 7 % of one pass
over the 1.39 M training points; all PDE parameters ended within 5 % of their
initial values (D0 1300 → 1243, r 0.300 → 0.303, K 2600 → 2564), so the
"estimates" reflect initialisation. `DataGenerator` is constructed with the same
PRNG key for both generators and reuses it every epoch, so the two streams draw
identical index sequences. The training loop recomputes all losses and a
forward pass outside `jit` every iteration, which dominates run time.
`output_file` in cell 5 is assigned but never used.

## Consequences for this project

- No number from the original notebook is used as a baseline for forecasting
  skill; the reproduction above is reported only as evidence for the audit.
- The corrected engine is implemented independently in `src/digital_twin/`.
- The MDCK data themselves are usable: layout, geometry labels and value ranges
  are consistent; units and time step are flagged as unverified.
