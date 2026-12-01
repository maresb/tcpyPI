"""Effect of one step (a -> b) on identical ERA5 soundings.

Usage: python report_step.py <profiles_converted.npz> <a>=<run_a.npz> <b>=<run_b.npz>
with the outputs of run_era5.py for two code versions.
"""
import sys
import numpy as np
(a, fa), (b, fb) = (x.split("=", 1) for x in sys.argv[2:4])
d = np.load(sys.argv[1]); sst, sp = d["sst_C"], d["sp_hPa"]
tc = (sst >= 26) & (sp >= 1000)
A_, B_ = np.load(fa), np.load(fb)
print(f"##### {a} -> {b}")
for s, src in enumerate(("cape_star", "cape_env")):
    A, B = A_["PI"][:, s], B_["PI"][:, s]
    tr = [f"{x}->{y}: {int(((A[:,2]==x)&(B[:,2]==y)).sum())}" for x in (1, 2, 4) for y in (1, 2, 4) if x != y and ((A[:,2]==x)&(B[:,2]==y)).any()]
    print(f"{src}: IFL=2 {int((A[:,2]==2).sum())} -> {int((B[:,2]==2).sum())}; IFL=4 {int((A[:,2]==4).sum())} -> {int((B[:,2]==4).sum())}; transitions: {', '.join(tr) or 'none'}")
    both = (A[:, 2] == 1) & (B[:, 2] == 1)
    for name, m in (("all", both), ("TC", both & tc)):
        dv = B[m, 0] - A[m, 0]; dp = B[m, 1] - A[m, 1]; dto = B[m, 3] - A[m, 3]; do = B[m, 4] - A[m, 4]
        f = lambda x: f"mean {np.nanmean(x):+.4f} p1 {np.nanpercentile(x,1):+.3f} p99 {np.nanpercentile(x,99):+.3f} min {np.nanmin(x):+.2f} max {np.nanmax(x):+.2f}"
        print(f"   {name:3s} n={m.sum():6d} VMAX[m/s] {f(dv)} |d|>0.5: {np.mean(np.abs(dv)>0.5)*100:.3f}% >1: {np.mean(np.abs(dv)>1)*100:.3f}%")
        print(f"       PMIN[hPa] {f(dp)}")
        print(f"       TO[K] {f(dto)} | OTL[hPa] {f(do)} | |dOTL|>50: {int((np.abs(np.nan_to_num(do))>50).sum())}")
lab = ["env @P[0]", "CAPE* @1000", "CAPE* @987.5", "CAPE* @962.5", "CAPE_M @1000", "CAPE_M @987.5", "CAPE_M @962.5"]
for k in (0, 2, 5):
    A, B = A_["CAPE"][:, k], B_["CAPE"][:, k]
    ok = (A[:, 3] == 1) & (B[:, 3] == 1)
    dc = B[ok, 0] - A[ok, 0]; rel = dc / np.maximum(A[ok, 0], 1.0)
    fl = int((A_["CAPE"][:, k, 3] != B_["CAPE"][:, k, 3]).sum() - (np.isnan(A_["CAPE"][:, k, 3]) & np.isnan(B_["CAPE"][:, k, 3])).sum())
    print(f"cape() {lab[k]:14s} flag changes {fl:5d} | dCAPE[J/kg] mean {dc.mean():+.3f} min {dc.min():+.2f} max {dc.max():+.2f} | relative mean {rel.mean()*100:+.3f}% max {rel.max()*100:+.2f}% | dLNB[hPa] min {np.nanmin(B[ok,2]-A[ok,2]):+.2f} max {np.nanmax(B[ok,2]-A[ok,2]):+.2f}")
