"""Iteration counts, CAPE at convergence, and the cape_env outflow level.

Usage: python report_diag.py <profiles_converted.npz> <directory>
<directory> holds the run_era5_diag.py outputs diag_upstream.npz (v1.5.0),
diag_pr1.npz (#5, maximum work), diag_pr2.npz (#5 + #6, first layer) and
diag_pr3.npz (#5 + #6 + #8, log-pressure interpolation). PR numbers are those
of maresb/tcpyPI. "TC" is SST >= 26 C and surface pressure >= 1000 hPa.
"""
import sys
import numpy as np
d = np.load(sys.argv[1]); sst, sp = d["sst_C"], d["sp_hPa"]; tc = (sst >= 26) & (sp >= 1000)
names = [("v1.5.0", "upstream"), ("#5", "pr1"), ("#5+#6", "pr2"), ("#5+#6+#8", "pr3")]
D = {k: np.load(f"{sys.argv[2]}/diag_{f}.npz")["D"] for k, f in names}
print("=== iterations of the PMIN loop, default outflow (converged columns)")
for k, _ in names:
    X = D[k][:, 0]; ok = X[:, 2] == 1
    for nm, m in (("all", ok), ("TC", ok & tc)):
        it = X[m, 5]
        print(f"  {k:9s} {nm:3s} mean {it.mean():5.2f} median {np.median(it):3.0f} p99 {np.percentile(it,99):4.0f} max {it.max():4.0f} | >20 iterations: {int((it>20).sum()):5d} | >50: {int((it>50).sum()):4d} | not converged: {int((X[:,2]==2).sum())}")
print("\n=== CAPE at convergence, default outflow, TC-relevant columns (J/kg): step differences")
for (ka, _), (kb, _) in zip(names[:-1], names[1:]):
    A, B = D[ka][:, 0], D[kb][:, 0]
    m = (A[:, 2] == 1) & (B[:, 2] == 1) & tc
    for j, lab in ((7, "CAPE_env (CAPEA)"), (8, "CAPE_M"), (9, "CAPE*"), (6, "PP at RMW [hPa]")):
        x = B[m, j] - A[m, j]
        print(f"  {ka:9s} -> {kb:9s} {lab:17s} mean {x.mean():+8.2f} p1 {np.percentile(x,1):+8.2f} p99 {np.percentile(x,99):+8.2f} min {x.min():+8.2f} max {x.max():+8.2f} | changed {np.mean(x!=0)*100:5.1f}%")
print("\n=== cape_env: boundary-layer parcel LNB relative to its lifting condensation level (converged or IFL=4)")
for k, _ in names:
    X = D[k][:, 1]
    conv = (X[:, 2] == 1)
    lnb, lcl, pp = X[:, 10], X[:, 12], X[:, 6]
    has = conv & ~np.isnan(lnb)
    below = has & (lnb >= lcl)            # LNB at a pressure above the LCL pressure: never condenses
    print(f"  {k:9s} IFL=1 {int(conv.sum()):6d} IFL=4 {int((X[:,2]==4).sum()):6d} | LNB below LCL: {int(below.sum()):6d} ({below.sum()/max(has.sum(),1)*100:5.2f}%) TC {int((below&tc).sum()):5d}"
          f" | LNB within 25 hPa of parcel: {int((has&(pp-lnb<25)).sum()):6d} | within 50: {int((has&(pp-lnb<50)).sum()):6d} | within 100: {int((has&(pp-lnb<100)).sum()):6d}")
u = D["v1.5.0"][:, 1]; p2 = D["#5+#6"][:, 1]
flipped = (u[:, 2] == 4) & (p2[:, 2] == 1)
lnb, lcl, pp = p2[:, 10], p2[:, 12], p2[:, 6]
print(f"\n  of the {int(flipped.sum())} columns v1.5.0 flags IFL=4 that #5+#6 defines: LNB below LCL in {int((flipped & (lnb >= lcl)).sum())} ({(flipped&(lnb>=lcl)).sum()/flipped.sum()*100:.1f}%); "
      f"parcel-to-LNB depth hPa p5/50/95 {np.percentile((pp-lnb)[flipped],[5,50,95]).round(2).tolist()}; LCL depth below parcel hPa p5/50/95 {np.percentile((pp-lcl)[flipped],[5,50,95]).round(1).tolist()}")
crit = (p2[:, 2] == 1) & (lnb >= lcl)
v15 = u[:, 2] == 4
print(f"  'LNB below LCL => undefined' under #5+#6 would flag {int(crit.sum())} + {int((p2[:,2]==4).sum())} already-flagged = {int(crit.sum() + (p2[:,2]==4).sum())} columns (v1.5.0 flags {int(v15.sum())}); "
      f"of v1.5.0's flagged columns it keeps {int((v15 & (crit | (p2[:,2]==4))).sum())}; it adds {int(((crit) & ~v15).sum())} that v1.5.0 does not flag; TC-relevant flagged: {int(((crit | (p2[:,2]==4)) & tc).sum())} (v1.5.0: {int((v15&tc).sum())})")
