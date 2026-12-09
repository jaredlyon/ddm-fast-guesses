# CS 275P clean DDM baseline

This milestone implements reproducible clean simulation, original EZ, and joint
maximum likelihood using PyDDM 0.9.0. Run from the private workspace with the
existing Python 3.12 environment.

```bash
cd ~/ddm-milestone-1
~/project/.venv/bin/python -B -m unittest discover -s tests -v
~/project/.venv/bin/python -B -m ddm_project.experiments \
  --seed 275 --repetitions 3 --n-per-condition 500 --validate > pilot.json
```

The JSON includes generating parameters, per-replicate estimates and wall
times, and mean, signed bias, RMSE, and failure counts across replicates.
Parameter summaries use successful fits. Validation uses the first
positive-control replicate for both a native PyDDM fit and a finer-grid fit.

## Model and data conventions

- The observed table has `condition` (`speed` or `accuracy`), `rt_s` (positive,
  finite seconds), and `choice` (1 for upper/correct and 0 for lower/error).
  RT units are declared by the schema. The likelihood also checks horizon
  coverage, which catches typical milliseconds entered as seconds.
- `simulate_clean` takes a `DDMParameters`, condition counts, and a NumPy
  `Generator`. It returns a `Simulation` containing observations, the generating
  parameters, and a separate row-aligned array of trial IDs. Each condition has
  its own random seed. The solver samples zero-shift decision times and the
  simulator adds the exact condition-specific non-decision time. Unexpected
  undecided draws raise an error. Increase the horizon for settings with slow
  tails.
- Separation is the full distance between boundaries. The solver receives half
  the separation, with midpoint start, unit diffusion noise, and explicit zero
  mixture. The default drift is 1.50, separations are 1.00 and 1.45, and the
  non-decision times are 0.300 s in the null. The positive control adds 0.040 s
  in accuracy. The primary contrast is accuracy minus speed.
- `DDMLikelihood` evaluates the joint RT and choice density in row order at
  `rt_s - t0`. It linearly interpolates analytical densities on the zero-shift
  grid and preserves support zeros. The default 1 ms grid extends to 16 s to
  accommodate slow candidates. The solver checks rectangular grid mass and
  trapezoidal mass against 1 with tolerance `2e-5`; it rejects inadequate
  coverage. `log_likelihood` also accepts nonnegative trial weights.
- `fit_ez` uses sample variance (ddof 1) of correct RTs, and returns a status
  per condition for degenerate inputs. Perfect, chance, and below-chance
  accuracy are reported as invalid under this project's EZ convention. Finite
  negative non-decision-time estimates are retained.
- `fit_mle` fits one drift and condition-specific separations and non-decision
  times. Default search bounds are drift [-4, 4], total separations [0.25, 2.5],
  and shifts [0, 0.8] seconds. Each shift bound is tightened to keep relevant
  decision RTs within the solver horizon and below the earliest observed
  onset. Bounded Powell searches from two starts in a unit-scaled box and
  returns the best finite estimate with its status and both attempts.
- The native comparison uses PyDDM's whole-bin shift and rounded RT lookup.
  It evaluates the native parameters under the project likelihood as an
  additional comparison on the same objective.

## Example

```python
import numpy as np
from ddm_project.ddm import POSITIVE_CONTROL, simulate_clean
from ddm_project.ez import fit_ez
from ddm_project.mle import fit_mle

sim = simulate_clean(POSITIVE_CONTROL, {"speed": 500, "accuracy": 500},
                     np.random.default_rng(275))
print(fit_ez(sim.trials))
print(fit_mle(sim.trials))
```

The EZ equations follow [Wagenmakers, van der Maas, and Grasman (2007)](https://doi.org/10.3758/BF03194023).
The 1 ms grid can fail the mass check for very narrow bounds and high drift,
for example total separation 0.25 and drift 4. The 0.5 ms grid passed that
check. Native fitting can report infinite negative log likelihood when a
candidate puts an observation in a zero-density bin.
