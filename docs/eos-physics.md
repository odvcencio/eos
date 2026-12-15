# EOS Physics Engine

The Wave 3 Universal Physics Engine combines a dimensional operator
contract (`runtime/physics`), a matrix-free solver stack
(`runtime/solver`), and science operators in `science/water`,
`science/ocean`, and `science/electrochem`. The CLI gate runner is
`cmd/eos/physics_cli.go`.

## Units (`runtime/physics/units.go`)

- `Dimension` is a `[7]int8` vector of SI exponents in `L M T I Theta N J`
  order, with `Mul`, `Div`, `Pow`, `Equal`, `IsDimensionless`, and
  `String`. Predefined values include `DimLength`, `DimMass`, `DimTime`,
  `DimCurrent`, `DimTemperature`, `DimAmount`, `DimVelocity`, `DimForce`,
  `DimPressure`, `DimEnergy`, `DimPower`, `DimVoltage`,
  `DimConcentration`, `DimDiffusivity`, `DimViscosity`,
  `DimPermeability`, and `DimConductivity`.
- `Quantity{Value, Dim}` rejects mismatched or non-finite operands in
  `Add`/`Sub` and division by zero in `Div`; `NewQuantity` constructs one.
- `ReferenceScales{Length, Mass, Time, Current, Temp, Amount}` requires
  finite positive scales (`Validate`), and converts with `Factor`,
  `ToDimensionless`, and `FromDimensionless`.

## Operator contract (`runtime/physics/operator.go`)

`PhysicalOperator` requires `Class()`, `Dim()`, `Residual(dst, u)`,
`JVP(dst, u, v)`, `VJP(dst, u, w)`, `Diagonal(dst, u)`, and
`Admissible(u)`. `EnergyOperator` adds `Energy(u)`. Classes are
`ClassSPD`, `ClassSymIndefinite`, `ClassNonsymmetric`, and `ClassDAE`.

Supporting utilities:

- `CheckAdjointDotTest(op, u, v, w, tol)` checks
  `<JVP(u,v), w> = <v, VJP(u,w)>` to a relative tolerance.
- `CertifiedJacobiAlpha(logit, lipBound, margin)` returns
  `2(1-margin)/lipBound * sigmoid(logit)` for `margin` in `(0,1)`;
  `CertifiedJacobiStep` applies it componentwise.
- `ProjectLinearConservation(uStar, rows, rhs, invW)` projects onto
  linear conservation rows in the inverse-weight metric, and
  `RelativeBudgetError` measures the worst row residual.

## Solver stack (`runtime/solver`)

- Krylov (`krylov.go`): `LinearOp` and `Preconditioner` are
  `func(dst, x/r []float64) error`. `PCG` solves SPD systems and
  `FGMRES` solves general systems, both under `KrylovConfig`
  (resolved defaults: `MaxIter=500`, `Restart=30`, `RelTol=1e-10`,
  `AbsTol=1e-12`). Convergence is checked against the true residual
  `b - A x`; non-finite values and non-positive curvature are errors.
- Newton (`newton.go`): `SolveNewtonFGMRES(sys, u, learnedPrecond,
  fallbackPrecond, cfg)` runs inexact Newton-Krylov with an adaptive
  forcing term `eta`, Armijo backtracking on `0.5*||r||^2`, the
  `NonlinearSystem.Admissible` check, and a descent-direction test
  using JVP/VJP. A failed learned-preconditioner step increments
  `LearnedFallbacks` and retries with the fallback builder. Resolved
  defaults include `MaxIter=50`, `ArmijoC=1e-4`, and `MaxBacktrack=25`.
- Adjoint (`adjoint.go`): `SolveAdjoint` solves the discrete adjoint
  system for `dJ/du` with FGMRES and returns `GradTheta`; it also
  provides `TaylorGradientTest` for gradient remainder checks.
- Optimizer (`adjoint.go`): `MinimizeLBFGSB` minimizes a boxed
  objective with Wolfe line search (Armijo fallback) under
  `LBFGSBConfig` (resolved defaults: `MaxIter=500`, `GradTol=1e-10`,
  `History=10`).

### Checkpointed unsteady adjoint (`runtime/solver/checkpoint.go`)

`RunCheckpointedAdjoint(model, u0, theta, cfg)` implements the unsteady
adjoint for a `StepModel` (`StepForward`, `StepAdjoint`,
`FinalObjective`). Checkpoints are stored at evenly spaced steps
(including step 0, at least two slots when `NumSteps > 0`, clamped to
`NumSteps+1`); each segment is recomputed forward from its checkpoint
before the reverse `StepAdjoint` sweep. `CheckpointResult` returns
`FinalState`, `Objective`, `GradTheta`, `PeakSlots`, and
`RecomputationSteps`.

## Learned preconditioner bridge (`runtime/physics/nedo_bridge.go`)

`NewNeDOPreconditioner(weights, csrRowPtr, csrColIdx, diagH, lipBound,
margin)` returns a `NeDOPreconditioner` whose `Build()` yields a
`solver.PrecondBuilder` and whose `Apply(dst, r)` drives the learned
model. A learned candidate is used only when it is finite, has
positive inner product with `r`, and has norm at most
`1e4 * alpha * ||r||`, where `alpha` is the certified Jacobi step at
logit 0; otherwise the certified Jacobi fallback is applied and
`Fallbacks` is incremented (`Calls` counts every `Apply`).
`BuildChainCSR(n)` builds a chain-graph CSR pattern.

### Reuse CPU buffers

Keep one preconditioner per concurrent solve. It reuses its temporary
arrays across scalar and vector calls to `Apply`. Each vertex's three
components share one fallback scale.

For direct CPU inference, keep a `nedo.CPUWorkspace` and pass it to
`weights.StepCPUInto` with a separate destination of length `3*N`.
The call updates the scale in the supplied history state.

For pressure warm starts, declare `var ws nedotrain.PressureWorkspace`
and call `ws.PredictInto(dst, weights, sample)` with one output value
per pressure row. Each call starts with empty history. Check divergence
before accepting the proposal and finish with the pressure projection.
Give concurrent calls separate workspaces and output arrays.

## Science operators

### Water: PNP and Poisson-Boltzmann (`science/water/pnp.go`, `poisson_boltzmann.go`)

- `PNP1D` (`NewPNP1D`) is a 1D Poisson-Nernst-Planck operator of
  dimension `3N` (potential, positive concentration, negative
  concentration), class `ClassNonsymmetric`. Face fluxes use the
  Scharfetter-Gummel Bernoulli function (`Bernoulli`,
  `BernoulliDeriv`); `FaceFluxes`, `Residual`, `JVP`, `VJP`, and
  `Diagonal` are provided, and `Admissible` requires positive
  concentrations.
- `PB1D` is a 1D Poisson-Boltzmann operator, class `ClassSPD`, solved
  by `SolvePB1D` through `SolveNewtonFGMRES` with a tridiagonal
  preconditioner. `SolvePB1DAdjoint` returns the objective and
  `dJ/dAmp` via `SolveAdjoint`.

### Water: RO spacer (`science/water/stokes_spacer.go`)

`DarcyStokes2D` is a staggered-grid (MAC) Darcy-Stokes channel;
`Solve()` returns `(u, v, p)` and `DivU` returns the maximum
divergence. `EvaluateROSpacer(theta)` couples the flow to a membrane
flux/concentration-polarization model and reports `ROSECEval.SEC`.
`OptimizeROSpacer` minimizes SEC with `solver.MinimizeLBFGSB` using
centered finite-difference gradients of `EvaluateROSpacer`, then
performs an **L-BFGS-B re-simulation**: base and optimized designs are
re-evaluated with fresh `EvaluateROSpacer` calls, and a worse
optimized SEC falls back to reduced-amplitude candidates, again
chosen by re-simulated SEC.

### Water: Donnan membrane (`science/water/membrane_transport.go`)

`SolveDonnanEquilibrium(cBulk, zFixedX)` returns a `DonnanState`
(`CPosMem`, `CNegMem`, `DonnanPotDimless`, `ExclusionRatio`,
`ElectroneutralityErr`, `EquilibriumErr`) satisfying
`cPos*cNeg = cBulk^2` and `cPos - cNeg + zFixedX = 0`.
`MembraneSaltRejection(cFeed, zFixedX, jw, peclet)` combines the
Donnan partition factor `2*cFeed/(cPos+cNeg)` with a fixed steric
passage factor and the Spiegler-Kedem relation, returning
`(cPermeate, rejection)`; with zero effective Peclet it returns
`(cFeed, 0)`.

### Ocean (`science/ocean/shallow_water.go`)

`ShallowWater1D` (`NewShallowWater1D`) advances depth `H` and
discharge `Q` with `Step(dt)`, using a Rusanov face flux with an
Audusse-type hydrostatic correction, reflective boundaries, and a
dry tolerance of `1e-14`. `MaxSpeed`, `TotalMass`, and `MinDepth`
summarize the state; `CheckPowerConsistentFSI` verifies
mass-weighted FSI power transfer.

### Electrochemistry (`science/electrochem/butler_volmer.go`)

`ButlerVolmerCurrent(i0, eta, alpha, tempK)` evaluates
`i0*(exp(alpha*eta*F/(R*T)) - exp(-(1-alpha)*eta*F/(R*T)))` with
`Faraday = 96485.33212` and `GasConstant = 8.314462618`;
`ButlerVolmerMolarFlux` divides by `Faraday`. `SphericalParticle1D`
(`NewSphericalParticle1D`) advances lithium concentration in
spherical shells with backward-Euler finite-volume steps
(`Step`, alias `BackwardEulerStep`), inventories lithium with
`TotalLithium`, and differentiates the step objective with respect
to `Ds` through `AdjointGradientDs` (via `SolveAdjoint`).

## `eos verify-physics` CLI

Usage: `eos verify-physics [--json]` (the only flag is `--json`; no
positional arguments). Text output is a `GATE / STATUS / DETAIL`
table followed by `overall: PASS (6/6 gates passed)`; `--json` emits
the full report with per-gate sections keyed by the gate names below.
Any failed gate makes the command return an error naming the failed
gates. Measured values from the verified runs:

| Gate | Check | Measured |
| --- | --- | --- |
| `jacobi_counterexample` | Uncertified `alpha=0.49` step on the 5-vector quadratic increases energy (relative change `0.572516`); the certified step (`CertifiedJacobiAlpha(0, 4.6, 0.05)`) decreases it | `uncertified alpha=0.49`, `certified alpha=0.206522` |
| `pnp_scharfetter_gummel` | `RunPNPVerification` (N=32,64,128,256): `O(h^2)` convergence, near-zero equilibrium flux, adjoint dot test | Poisson rel. errors `8.029e-4 -> 1.255e-5`, `max_eq_flux=1.137e-13` |
| `pb_implicit_adjoint` | `RunPBAdjointVerification` (N=64): implicit adjoint gradient vs centered finite differences | `J=1.054672`, `dJ/da=0.105483`, `fd_diff=6.079e-11` |
| `ro_spacer_sec_opt` | `RunROSpacerVerification`: Poiseuille `O(h^2)` on Ny=8,16,32, then L-BFGS-B re-simulation with `opt_sec < base_sec` and `max_div < 1e-10` | SEC reduced vs base (see `--json` `base_sec`/`opt_sec`/`reduction_pct`) |
| `ocean_lake_at_rest` | `RunOceanVerification` (N=64, 100 steps): lake at rest over variable bed, mass conserved, positive depth | `lake_max_speed=0` |
| `electrochem_li_conservation` | `RunElectrochemVerification`: spherical-particle lithium conservation and adjoint/FD gradient agreement | `li_mass_rel_err=1.25e-16` |
