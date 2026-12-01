# Potential intensity reference calculations

`pcmin.m` is Kerry Emanuel’s MATLAB source downloaded on 2026-12-01.
The 10,290 bytes (including CRLF) have SHA-256
`b1ad9f87d25d432ad4e2abd14682f130d7c09d4e750e3347e8dd99adce448940`.
The January 2017 correction starts the CAPE calculation at the first
sounding level at or above the parcel origin. This matters when the PI loop
moves the parcel between model levels. [MIT source](https://texmex.mit.edu/pub/emanuel/TCMAX/pcmin.m) · [Emanuel’s revision note](https://texmex.mit.edu/pub/emanuel/TCMAX/Note%20on%20revision%20to%20MATLAB%20code.pdf)

| | Emanuel 2017, `pcmin` | Historical Gilford copy, `pc_min` |
|---|---|---|
| PI outputs in native order | PMIN (hPa), VMAX (m/s), TO (K), IFL | PMIN, VMAX, TO, LNB (hPa), IFL |
| CAPE lower bound | First level with P ≤ parcel pressure | Always first sounding level |
| Retained upper levels | P > 59 hPa | P > 50 hPa |
| Pressure iteration stopping threshold | 0.2 hPa | 0.5 hPa |
| SST ≤ 5 °C | PMIN=VMAX=0, TO=230 K, IFL=0 | PMIN=VMAX=TO=LNB=0, IFL=0 |

Gilford’s 2015–16 changes expose the interpolated pressure at the
zero-buoyancy crossing through both functions. The historical code also
has return paths with unassigned outputs (e.g. LNB for invalid temperature).
Its embedded revision history and the historical fields in `data/sample_data.nc`
document the reference used by the original port. The old
`reference_calculations.m` script requires external MERRA2 files and
overwrites that dataset.

## Smoke test

From the repository root, install the locked interpreter and run the checks.

```sh
pixi install --locked -e octave
pixi run --locked -e octave pc-min-octave
```

The standalone Octave env and five rounded historical profiles come from
[fork PR #2](https://github.com/maresb/tcpyPI/pull/2). The driver also checks
the published file’s digest and all four outputs on the Atlantic MDR profile.
The lock contains conda-forge builds for Linux x86-64 and Intel and Apple
Silicon macOS. The Python environments also support Windows.

The [Python comparison and diagnostic report](../reference/README.md) cover
the complete MERRA2 sample, parcel tests and PI pressure-iteration traces.
