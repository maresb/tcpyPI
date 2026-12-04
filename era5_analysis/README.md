# ERA5 buoyancy-topology analysis

Population study of lifted-parcel buoyancy topologies and LNB-convention
sensitivity over 569,478 random ERA5 ocean columns (1980–2024), for the three
parcels used by the tcpyPI potential-intensity calculation. Companion to
`discontinuity_analysis/` (the issue #77 root-cause study): this directory
measures, at climatological scale, how often the multi-crossing buoyancy
structures behind that failure occur and how much the LNB definition matters.

There are two generations of results here:

- **December 2026, JMIN-aware** (sections 1–3 below). Every number comes from
  the real tcpyPI kernels, run on identical soundings: v1.5.0 against the
  maximum-work CAPE and first-layer changes (pull requests #5 and #6 on
  maresb/tcpyPI).
- **July 2026** (section 4). Those scans integrate every parcel from the
  lowest sounding level, which is tcpyPI v1.4 level handling, with
  re-implemented kernels. Since v1.5.0 (`JMIN`, dgilford/tcpyPI#89) levels
  below the parcel no longer enter CAPE, so the July numbers for parcels B and
  C and all of its PI values are superseded. Parcel A is unaffected.

"TC-relevant" means SST ≥ 26 °C and surface pressure ≥ 1000 hPa (184,856
columns). 476,102 columns have SST > 5 °C, the range in which `pi()` runs.

## Data

Input sample (public ARCO-ERA5, no credentials needed to rebuild):

    s3://gridded-data-dev/bmares/2026-07-18-era5-tcpypi-sample/
        tcpypi_inputs_1000h_seed20260718.parquet   (~40 MB,  ~142k columns)
        tcpypi_inputs_4000h_seed20260719.parquet   (~154 MB, 569,478 columns)

Rebuild from scratch with `build_tcpypi_era5_sample.py` (see its docstring for
the exact commands and the conversion recipe; schema metadata inside the
parquet carries units, levels, sampling parameters, and caveats).

All scripts read and write a work directory: `export ERA5_SCRATCH=...`
(default: `./work`). `convert.py` turns the parquet at
`$ERA5_SCRATCH/profiles.parquet` into `profiles_converted.npz` (units,
bottom-up level order, r = q/(1-q)). Surface pressure stands in for mean sea
level pressure. A few columns are lakes with a low surface pressure, where the
lowest levels are below the surface.

## 1. Comparing tcpyPI versions on identical soundings (`compare/`)

`compare/run_era5.py` runs whichever tcpyPI source tree `TCPYPI_SRC` points at
on the sample and stores `pi()` for both outflow sources and `cape()` for seven
fixed parcels. Run it once per version, then compare:

    TCPYPI_SRC=<v1.5.0 tree>/src  python compare/run_era5.py $ERA5_SCRATCH/profiles_converted.npz era5_upstream.npz
    TCPYPI_SRC=<#5 tree>/src      python compare/run_era5.py $ERA5_SCRATCH/profiles_converted.npz era5_pr1.npz
    TCPYPI_SRC=<#6 tree>/src      python compare/run_era5.py $ERA5_SCRATCH/profiles_converted.npz era5_pr2.npz
    python compare/report.py $ERA5_SCRATCH/profiles_converted.npz \
        v1.5.0=era5_upstream.npz '#5'=era5_pr1.npz '#5+#6'=era5_pr2.npz

The whole sample takes a few seconds per version. `compare/report_step.py`
prints the effect of a single step in more detail.

`pi()` does not return its iteration count, the parcel pressure it converged
at, or the three CAPEs. `compare/run_era5_diag.py` replicates the `pi()` loop
(identical in all of these versions; only `cape()` differs) around each
version's own `cape()` and returns them. It is accepted only if it reproduces
the kernel's VMAX, PMIN, IFL, TO and OTL exactly on every column, which it
does for v1.5.0, #5, #5+#6 and #5+#6+#8. `compare/report_diag.py` summarizes
the result.

Outputs kept here: `compare/report_three_way.txt` and `compare/report_diag.txt`.

Pull requests on maresb/tcpyPI: #5 maximum-work CAPE; #6 first-layer
trapezoid (on #5); #8 log-pressure interpolation (on #6); #12 flag for an LNB
at the top of the profile (on #6).

### Three-way table (476,102 columns with SST > 5 °C)

| | v1.5.0 | #5 | #5 + #6 |
|---|---|---|---|
| Default outflow: not converged (`IFL=2`) | 4 | 1 | 0 |
| of which TC-relevant | 3 | 0 | 0 |
| `cape_env`: undefined outflow (`IFL=4`) | 25,354 | 38,141 | 214 |
| `cape_env`: not converged (`IFL=2`) | 3 | 3 | 0 |

Default outflow, VMAX against the previous column:

- v1.5.0 → #5: bit-identical on 77.7% of columns; more than 1 m/s on 1.61% and
  more than 5 m/s on 0.65%; range −5.6 to +18.9 m/s. TC-relevant: more than
  1 m/s on 0.08%, range −1.83 to +0.36 m/s; PMIN up to +7.6 hPa.
- #5 → #5 + #6: +0.05 m/s on average. TC-relevant: +0.07 m/s on average, range
  −0.33 to +0.52 m/s; PMIN −0.32 hPa on average.

From `compare/report_diag.txt`: the PMIN loop takes a median of 3–4 iterations
(6 on TC-relevant columns) and never more than 9 in any version. Of the 25,249
columns where v1.5.0 reports an undefined `cape_env` outflow and #5 + #6
reports one, the boundary-layer parcel's LNB is below its lifting condensation
level in 95% (median 2.1 hPa above the parcel).

## 2. JMIN-aware parcel diagnostics

1. `compare/pi_replica.py` (run once per version, like the driver above):
   the same replica of the `pi()` loop, again checked for exact equality with
   the kernel, which also evaluates the three parcels on identical states with
   the sounding retained up to 30 hPa. The "max" run (#5 + #6) goes first; the
   others take its parcel pressure as the reference:

       TCPYPI_SRC=<#6 tree>/src     python compare/pi_replica.py $ERA5_SCRATCH/profiles_converted.npz $ERA5_SCRATCH/replica_max.npz
       TCPYPI_SRC=<v1.5.0 tree>/src python compare/pi_replica.py $ERA5_SCRATCH/profiles_converted.npz $ERA5_SCRATCH/replica_top.npz $ERA5_SCRATCH/replica_max.npz
       TCPYPI_SRC=<#5 tree>/src     python compare/pi_replica.py $ERA5_SCRATCH/profiles_converted.npz $ERA5_SCRATCH/replica_pr1.npz $ERA5_SCRATCH/replica_max.npz

2. `scan_jmin.py --validate`: the buoyancy topology of each parcel from its
   own pressure upward. Parcel A is lowest-level air lifted from `P[0]`;
   parcels B (boundary layer) and C (saturated at the SST) start at the parcel
   pressure of the last "max" iteration, with the parcel's own buoyancy there
   as the first node. `--validate` checks that the maximum work over the
   scan's candidates equals the real #5 + #6 `cape()`: it does, to 3e-14, with
   the same LNB, on every parcel of every column.
3. `surprises.py`: the numbers below (`surprises_jmin.txt`).
4. `prep_artifact_data.py` + `sounding_scope_template.html`: the interactive
   "Sounding Scope" flipbook. The payload holds a binary-packed table of every
   column (so counts and densities are exact under any filter) and curves for
   a stratified sample; injecting `artifact_data.json` at the template's
   `__DATA__` placeholder gives one self-contained page, which has to stay
   under 16 MiB to be published.

The topology uses the sounding up to 30 hPa (`ptop=20`), the lowest ceiling
that sees every buoyancy crossing in the sample; no parcel is buoyant at that
top. `pi()` itself uses `ptop=50`, which cuts the sounding at 70 hPa.

## 3. Which of the July surprises persist

The July flipbook raised three surprises under v1.4 level handling. With
JMIN-aware parcels and the real kernels:

**(a) "Both PI parcels are always buoyant where they start; the negative tail
at the bottom exists only for the environmental parcel." Persists.**

- Parcel B is buoyant at its own pressure in 99.86% of columns (TC-relevant
  99.81%), parcel C in 94.5% (TC-relevant 99.90%; the exceptions are cold
  SSTs).
- Parcel A starts with a negative region in 49.6% of columns (TC-relevant
  32.2%).
- New: for parcel B that starting buoyancy is often a sliver. Its first zero
  crossing is between the parcel and `JMIN` in 1.95% of columns and in the
  first full layer in 17.0% (TC-relevant 0.32% and 0.85%), and that sliver is
  the maximum-work LNB in 12.2% of columns (TC-relevant 0.33%). This is what
  drives the `cape_env` question in #6.

**(b) "Net area in and above the inversion: both signs are frequent."
Persists.** Among parcels with two or more candidate LNBs, the net area above
the lowest candidate is negative in 33% (A), 29% (B) and 34% (C) and positive
in the rest; on TC-relevant columns 30% (A) and 34% (B). Two or more
candidates occur for 35% of parcel A, 30% of B and 8% of C (TC-relevant 66%,
16% and 0.2%).

**(c) "The effect on PI is larger than expected and goes either way, depending
on which parcel's LNB moves." Persists, and the direction follows the
parcel.** v1.5.0 → #5 + #6, default outflow:

- Parcel C's LNB moves in 3.8% of columns: VMAX rises by more than 1 m/s on
  7,881 and falls by more than 1 m/s on 707 (range −3.8 to +18.9 m/s). These
  are almost all outside the TC-relevant set (one column inside it).
- Parcel B's LNB moves, C's does not, in 17.0%: VMAX only falls (165 columns
  by more than 1 m/s, down to −5.6 m/s).
- Only the environmental CAPE changes in 5.7%: VMAX moves by less than
  0.5 m/s, PMIN by up to +7.7 hPa.
- TC-relevant columns: no VMAX increase above 1 m/s, a decrease above 1 m/s on
  0.05%, range −1.78 to +0.52 m/s.

Topology frequencies barely change from July, because the levels the JMIN fix
removes are few. TC-relevant: parcel A `+-+-` 32%, `-+-` 18%, `+-+-+-` 17%,
`+-` 14%; parcel B `+-` 84%, `+-+-` 13%; parcel C `+-` 99.7%.

## 4. July 2026 pipeline (v1.4 level handling; superseded for B, C and PI)

These scripts are kept for reference. They integrate every parcel from the
lowest sounding level and implement the LNB conventions themselves, including
the first-crossing and lifted-ballistic ("reach") conventions that were
dropped afterwards.

1. `buoyancy_scan.py`, `validate_scan.py`, `export_stats.py`: environmental
   parcel topology under four LNB conventions, validation, statistics.
2. `pi_conv.py`: full `pi()` under four conventions (2.28M solves).
3. `scan_final.py`: three-parcel scan (B and C at the converged pressure, but
   with the levels below the parcel included).
4. `scan_pi_parcels.py`: earlier two-parcel scan and a quadrature comparison.
5. `gen_curves.py` + `plot_curves.py`: spaghetti figures per topology class
   (`figures/curves_parcel_{A,B,C}.png`).

Results from that pipeline, TC-relevant subset:

- The pre-v1.5 LNB rule failed to converge on 8 of 476k columns; the JMIN fix
  of v1.5.0 changes which columns fail (4 today, see the table above).
- `E_top` clamped to 0 while `E_max` > 0 on 15.4% (A), 1.75% (B) and 0.00% (C)
  of columns.
- Column ceiling: with tcpyPI's own `ptop=50` the sounding is cut at 70 hPa and
  1.24% of TC-relevant parcel C profiles are still buoyant at that top, with
  their true crossings at a median 68.6 hPa. With the sounding retained to
  30 hPa (`ptop=20`) none are; the highest crossing in the sample is at
  47.6 hPa. The 30–20 hPa layer cannot be retained: the entropy solver fails
  there on 21 columns.
- Strict from-rest ballistic CAPE is degenerate for surface-launched
  environmental parcels (zero buoyancy at launch by construction).

Outputs referenced above (results parquets, npz files) are regenerated by the
pipeline; the two published to date live next to the input sample on S3.
