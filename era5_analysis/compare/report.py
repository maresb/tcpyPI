"""Compare run_era5.py outputs of several tcpyPI versions on identical soundings.

Usage:
    python report.py <profiles_converted.npz> <label>=<run.npz> <label>=<run.npz> [...]

Prints, for each outflow source, the flag counts of every version and, for
each consecutive pair of versions (and the first against the last), the flag
transitions and the changes in VMAX, PMIN, TO and OTL; then the changes in
CAPE for the fixed parcels. "TC" is SST >= 26 C and surface pressure >= 1000 hPa.
"""
import sys

import numpy as np

d = np.load(sys.argv[1])
sst, sp = d["sst_C"], d["sp_hPa"]
runs = [a.split("=", 1) for a in sys.argv[2:]]
R = {k: np.load(f) for k, f in runs}
names = [k for k, _ in runs]
tc = (sst >= 26) & (sp >= 1000)
valid = R[names[0]]["PI"][:, 0, 2] != 0
print(f"columns {len(sst)}, SST>5C {int(valid.sum())}, TC-relevant (SST>=26C, sp>=1000hPa) {int((valid & tc).sum())}\n")

pairs = list(zip(names[:-1], names[1:]))
if len(names) > 2:
    pairs.append((names[0], names[-1]))

for s, src in enumerate(("cape_star", "cape_env")):
    print(f"=== pi(), outflow_source={src}")
    print("  flags            " + "".join(f"{k:>12s}" for k in names))
    for fl, name in ((1, "IFL=1"), (2, "IFL=2"), (4, "IFL=4")):
        print(f"  {name:6s} all      " + "".join(f"{int((R[k]['PI'][:, s, 2] == fl).sum()):12d}" for k in names))
        print(f"  {name:6s} TC       " + "".join(f"{int(((R[k]['PI'][:, s, 2] == fl) & tc).sum()):12d}" for k in names))
    for ka, kb in pairs:
        A, B = R[ka]["PI"][:, s], R[kb]["PI"][:, s]
        tr = []
        for x in (1, 2, 4):
            for y in (1, 2, 4):
                c = int(((A[:, 2] == x) & (B[:, 2] == y)).sum())
                if c and x != y:
                    tr.append(f"{x}->{y}: {c} (TC {int(((A[:, 2] == x) & (B[:, 2] == y) & tc).sum())})")
        print(f"  {ka} -> {kb}: flag transitions: {', '.join(tr) if tr else 'none'}")
        both = (A[:, 2] == 1) & (B[:, 2] == 1)
        for name, m in (("all", both), ("TC", both & tc)):
            dv = B[m, 0] - A[m, 0]
            dp = B[m, 1] - A[m, 1]
            dto = np.nan_to_num(B[m, 3] - A[m, 3])
            do = np.nan_to_num(B[m, 4] - A[m, 4])
            print(f"     {name:3s} n={m.sum():6d} VMAX: identical {np.mean(dv == 0)*100:5.1f}% mean {dv.mean():+.3f} "
                  f"|d|>0.5 {np.mean(np.abs(dv) > 0.5)*100:5.2f}% >1 {np.mean(np.abs(dv) > 1)*100:5.2f}% "
                  f">5 {np.mean(np.abs(dv) > 5)*100:5.2f}% range [{dv.min():+.2f},{dv.max():+.2f}]"
                  f" | PMIN mean {dp.mean():+.3f} range [{dp.min():+.2f},{dp.max():+.2f}]"
                  f" | |dTO|>1K {int((np.abs(dto) > 1).sum())} |dOTL|>50hPa {int((np.abs(do) > 50).sum())}"
                  f" | TO nan->fin {int((np.isnan(A[m, 3]) & ~np.isnan(B[m, 3])).sum())}"
                  f" fin->nan {int((~np.isnan(A[m, 3]) & np.isnan(B[m, 3])).sum())}")
    print()

print("=== cape() for fixed parcels (CAPED J/kg)")
lab = ["env @P[0]", "CAPE* @1000", "CAPE* @987.5", "CAPE* @962.5", "CAPE_M @1000", "CAPE_M @987.5", "CAPE_M @962.5"]
for ka, kb in pairs[: len(names) - 1]:
    print(f"  {ka} -> {kb}")
    for k in range(7):
        A, B = R[ka]["CAPE"][:, k], R[kb]["CAPE"][:, k]
        ok = ~np.isnan(A[:, 3])
        A, B = A[ok], B[ok]
        same = ((A == B) | (np.isnan(A) & np.isnan(B))).all(axis=1)
        dc = B[:, 0] - A[:, 0]
        f14 = int(((A[:, 3] == 1) & (B[:, 3] == 4)).sum())
        f41 = int(((A[:, 3] == 4) & (B[:, 3] == 1)).sum())
        print(f"     {lab[k]:14s} identical {same.mean()*100:6.2f}% | IFLAG 1->4 {f14:6d} 4->1 {f41:6d} | "
              f"dCAPE mean {dc.mean():+8.2f} median {np.median(dc):+7.2f} min {dc.min():+8.2f} max {dc.max():+8.2f} | "
              f"|d|>1 {np.mean(np.abs(dc) > 1)*100:5.2f}% >100 {np.mean(np.abs(dc) > 100)*100:5.2f}%")
