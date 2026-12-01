# Where Python PI differs from Emanuel’s 2017 reference

Across the 54,596 complete warm MERRA2 soundings, matching the outer-loop
gas-constant ratio, stopping criterion and retained levels reproduces every
mutually finite PMIN, VMAX and TO on the recorded Linux run. The two codes
use different signals for missing outflow and non-convergence. The counts
and magnitudes below apply to this corpus. [Generated results](RESULTS.md)

## Reproduction

Run from the repository root. The full study needs three pinned commits from
the fork’s implementation experiments. The fetch below brings in their shared
history. The smaller CI parity suite runs on the checked-out Python implementation.

```sh
pixi install --locked -e octave -e test-xarray-latest
pixi run --locked -e octave pc-min-octave
pixi run --locked -e test-xarray-latest reference-parity
git fetch --no-tags https://github.com/maresb/tcpyPI.git 095c7b3a9d549739c7dc00d4e49b6b3c9a1b911b
pixi run --locked -e test-xarray-latest reference-study --output reference-results --jobs 4
```

The full workflow publishes the **pcmin-comparison** Actions artifact on
changes to the tracked results, and supports manual dispatch. The ordinary
Python suite and runtime have no Octave dependency. [Full study workflow](../.github/workflows/reference-study.yaml)

| File in the artifact | Contents |
|---|---|
| `comparison.npz` | Native Octave and Python arrays, reference CAPE and pressure-loop diagnostics, normalized expected shared outputs, per-cell mechanism bitmask and coordinate vectors. Arrays have shape (month, latitude, longitude[, field]). |
| `manifest.json` | Native field order, bit values, configurations, source trees, file hashes, runtime versions, counts and branch-specific case identifiers. Also embedded in the NPZ. |
| `focused.json` | Each input, native outputs, parameter interventions, both pressure histories, direct CAPE diagnostics, Python-only options and revision outputs. JSON null denotes a missing numeric value. |
| `RESULTS.md` | Regenerated counts and comparison statistics. |

For example, the following extracts every iteration-limit case with its two
native status values. Use `manifest["instrumented_fields"]` to decode a row
of `observed_state`, or a pressure history in the focused records.

```python
import json
import numpy as np

with np.load("reference-results/comparison.npz") as data:
    manifest = json.loads(str(data["manifest"]))
    mask = data["mechanism"] & manifest["mechanism_bits"]["iteration_limit"]
    for i, j, k in np.argwhere(mask):
        coords = (data["month"][i], data["lat"][j], data["lon"][k])
        print(coords, data["official"][i, j, k, 3], data["main"][i, j, k, 2])
```

## Input and algorithm audit

* The tracked upstream-main dataset is the global 2004 MERRA2 monthly grid
  (12 × 73 × 144, 31 levels). Historical preprocessing multiplied specific
  humidity by 1,000 and used it as an approximation to mixing ratio. Both
  sides receive identical stored values. The six convergence regressions use
  their existing input definitions, including the float32-to-float64 conversion
  and `r=q/(1−q)` for the three ERA5 cases. [Historical preprocessing](../matlab_scripts/reference_calculations.m)
* Both PI entry points take decreasing pressure in hPa, SST and air
  temperature in °C, and mixing ratio in g/kg. Direct CAPE calls take kelvin
  and kg/kg. The batch protocol carries little-endian binary64 vectors to
  Octave. Identical all-missing land columns share one actual reference call.
  Every grid coordinate has a result. The sample and MIT source are hash-checked
  against the independent runs.
* Both codes lift the environmental parcel from the first level, then evaluate
  a boundary-layer parcel and a parcel saturated at SST at min(PM,1000 hPa).
  Defaults are reversible ascent, Ck/Cd=0.9, dissipative heating on, surface-wind
  factor 0.8, eye exponent 2 and saturated-parcel outflow. CAPE uses CPD=1005.7,
  CPV=1870, CL=2500, RD=287.04, RV=461.5 and ALV0=2.501×10⁶ in SI units.
  The entropy solve stops at 0.001 K and bails out past 500 iterations or if
  saturation vapor pressure exceeds P−1 hPa in both codes.
* Official CAPE retains P > 59 hPa. Python excludes its nearest level to
  `ptop` and everything above it. At the shipped 50 hPa both retain down to
  70 hPa on the sample. In `cutoff-tie`, 60 and 40 hPa straddle the target
  equally. Python drops 60, while Octave retains it. Moving Python’s target
  to 40 retains 60 on both sides. With only this change in Python, TO drops
  3 K. The synthetic direct-parcel grid also includes exactly 59 hPa.
* v1.5.0 and upstream main were executed independently at `144624395813` and
  `a427c9669a1d`. Their complete Python source trees have the same Git object
  ID. The three experimental branches are tested on the focused cases only.
  All hashes are in the manifest. The untouched four-output reference has no
  LNB output. Direct CAPE comparisons use its extracted, unedited subfunction.
  Crossing pressure, buoyancy, accumulated areas and pressure histories come
  from an explicitly instrumented copy. The harness verifies its native
  outputs against untouched Octave calls. [Test-only adaptations](adaptations.py)

## How the differences arise

**Pressure convergence.** The outer loop starts at 970 hPa in both codes. It
stops at a step of at most 0.5 hPa in Python and 0.2 hPa in MIT. Changing only
that threshold in Python changes a shared output on 21,567 complete soundings.
The full record contains the intervening measurement (`stop_02`) for every
cell. The 62 native reference failures occur over SSTs of 27.52–30.29 °C.
Each hits the 201-iteration limit while the shipped Python loop converges.
At September, 2.5°S, 172.5°E (flat index 89565), the reference alternates
between 899.7604 and 900.0923 hPa. JMIN changes from level 6 to 5 across
900 hPa. CAPE* changes from 13,074 to 13,112 J/kg. The returned PMIN=MSL and
VMAX=0 are failure sentinels. Shipped Python returns 868.38 hPa and 89.65 m/s.

In the one cycle with fixed JMIN (April, 12.5°S, 122.5°W, index 37463), the
boundary-layer parcel’s highest buoyant level alternates between levels 13 and
20. Including the negative area beneath the upper region drops its CAPE from
136.98 to 33.87 J/kg. The saturated parcel keeps its outflow level. The
`two-positive-regions` direct probe isolates this behavior with prescribed
buoyancies and a fixed parcel pressure. The `pressure-floor` case exercises
the independent PM < 400 hPa early exit. When either implementation fails
its pressure loop, MIT returns IFL=0, MSL, zero wind and its last TO. Python
returns IFL=2 with missing physical outputs.

**Outer-loop epsilon.** Within CAPE both use RD/RV. In the outer PI loop MIT
uses 0.622 in the two parcel mixing ratios and surface density temperatures.
Python uses RD/RV throughout. At a fixed pressure the parcel moisture is
already different before the first pressure update. Using the MIT value at
those four expressions after matching the stopping threshold changes shared
outputs on 52,976 complete soundings. At index 28514 (March, 40°S, 175°W), the
final saturated parcel’s highest buoyant level changes from 14 to 17. The
corresponding TO changes by 10.213 K. There are six changes of convergence
outcome between the stopping-only and fully matched controls. Their raw status
values and locations are in the ledger. On the focused PI corpus the reverse
experiment changes the Octave settings one at a time and records each output.

**Missingness and input validity.** At SST ≤ 5 °C the published code returns
(0 hPa, 0 m/s, 230 K, IFL=0), and Python returns missing physical outputs
with IFL=0. At the 42,936 fully masked cells Octave returns missing physical
outputs with IFL=1 and Python detects the missing SST with IFL=0. Among the
675 warm incomplete soundings the lowest temperature is missing in every case.
Python reports IFL=3 and three missing shared physical outputs. The published
code has no equivalent missing-profile gate. It returns IFL=1 and missing
PMIN throughout this group. Missing surface air temperature propagates
through the mean density temperature into the first pressure update. The
loop terminates on a NaN comparison after one iteration. VMAX and TO are
finite on the 627 cells with a saturated-parcel crossing. The other 48
return the missing surface air temperature as the outflow sentinel, which
also makes the wind missing. The ledger checks these signatures per cell.

**Undefined outflow.** On 1,560 matched successful soundings the saturated
parcel has no buoyant level strictly above JMIN. Direct observation confirms
zero CAPE*, and official TO equals the lowest air temperature on every one.
Python reports missing TO and OTL while using the sentinel temperature inside
the efficiency calculation. Direct CAPE returns flag 4 where MIT returns 1.
Zero CAPE alone cannot identify this case. A column with negative net work
can have a genuine upper crossing. With the parcel above every retained level,
MIT’s subfunction raises an undefined-JMIN exception and Python returns zero
CAPE and flag 4. Both outcomes are recorded. Python’s optional environmental
outflow and missing-profile switches have dedicated Python-only records.

**Implementation branches.** Each comparison changes one commit in the
max-work → first-layer trapezoid → log-pressure series. In the two-region
dry parcel, the measured positive, residual and negative areas are 19.293,
2.065 and 66.973 J/kg. Integrating to the highest crossing gives zero after
clamping. Max-work chooses the lower crossing and returns 21.460 J/kg. All
three marginal ERA5 profiles converge on that branch. Integrating from the
parcel’s own buoyancy changes this probe to 23.223 J/kg. Log-pressure
interpolation changes it to 23.216 J/kg and shifts the crossing from 942.857
to 942.789 hPa. The shallow March #89 regression at 999.9 hPa changes from
zero to 3.320 J/kg on the first-layer branch. The input, outputs and parent
comparisons for every changed case are in the artifacts. [Revision selection](revisions.py)

**Numerical residuals.** The Linux full run finds zero residual for every
mutually finite shared matched value. The comparison tests use absolute-unit
ceilings of 10⁻⁹ hPa, 10⁻⁹ m/s and 10⁻¹⁰ K for finite PI, and 10⁻⁹ J/kg for
CAPE. In the focused Linux comparisons the maximum finite residuals after JSON
transport were 1.14×10⁻¹³ hPa, 0 m/s and 0 K. The ceilings leave headroom
for platform math-library differences at a scale far below the smallest
reported physical effects. Status, missingness and
the instrumented-vs-native check are exact. Any larger residual is retained
and fails the full command. The investigation found no unexplained grid cells
and required no production kernel changes.
