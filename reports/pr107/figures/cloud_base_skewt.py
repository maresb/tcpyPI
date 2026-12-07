"""Cloud-base skew-T figure for PR #107: where cape() switches a lifted parcel to the moist adiabat.

Every thermodynamic quantity comes from this branch's own src/tcpyPI, evaluated for the
Arabian Sea column in tests/test_outflow_source.py::_no_env_lnb_profile. Run from any
directory with numpy, numba and matplotlib available:

    python reports/pr107/figures/cloud_base_skewt.py [output.png]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from tcpyPI import constants as C  # noqa: E402
from tcpyPI import utilities as U  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "cloud_base_skewt.png")

# ---- parcel (CAPEM parcel of the Arabian Sea column, as in the PR #107 report) ----
MSL, T0C, R0, PP = 1010.16, 27.17, 11.9037e-3, 987.5
TP = T0C + 273.15
RP = C.EPS * R0 * MSL / (PP * (C.EPS + R0) - R0 * MSL)
S = U.entropy_S(TP, RP, PP)
RH = min(U.ev(RP, PP) / U.es_cc(TP - 273.15), 1.0)
P_EMP = U.e_pLCL(TP, RH, PP)
KD = C.RD / C.CPD


def tsat(p, r=RP):
    le = np.log(U.ev(r, p) / 6.112)
    return 273.15 + 243.5 * le / (17.67 - le)


def ssat(p):
    return U.entropy_S(tsat(p), RP, p)


def t_unsat(p):
    tg = tsat(p)
    step = (S - U.entropy_S(tg, RP, p)) * tg / (C.CPD + RP * C.CPV)
    while abs(step) > 1e-12:
        tg += step
        step = (S - U.entropy_S(tg, RP, p)) * tg / (C.CPD + RP * C.CPV)
    return tg + step


def t_moist(p, s=S, rt=RP):
    """Saturated-branch solution of s_sat(T; p) = s (the solver cape() calls), to 1e-12 K."""
    tg = tsat(p)
    for _ in range(200):
        tc = tg - 273.15
        rg = U.rv(U.es_cc(tc), p)
        alv = U.Lv(tc)
        sl = (C.CPD + rt * C.CL + alv * alv * rg / (C.RV * tg * tg)) / tg
        sg = (C.CPD + rt * C.CL) * np.log(tg) - C.RD * np.log(p - U.ev(rg, p)) + alv * rg / tg
        d = (s - sg) / sl
        tg += d
        if abs(d) < 1e-12:
            break
    return tg


def bisect(f, a, b):
    fa = f(a)
    for _ in range(200):
        m = 0.5 * (a + b)
        fm = f(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


P_STAR = bisect(lambda p: S - ssat(p), 600.0, PP)
TD = tsat(PP)
T_LCL = tsat(P_STAR)

# ---- skew-T coordinates ----
K = 35.0  # skew (K per unit ln p)


def sx(T, p):
    return (np.asarray(T) - 273.15) + K * np.log(1000.0 / np.asarray(p))


# ---- palette (dataviz reference slots 1-3, validated all-pairs) and text inks ----
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"mathtext.fontset": "cm", "font.size": 9.5, "axes.edgecolor": "#999999"})

fig = plt.figure(figsize=(12.5, 6.6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.75], left=0.06, right=0.985, top=0.86, bottom=0.2, wspace=0.16)
ax0 = fig.add_subplot(gs[0])
ax1 = fig.add_subplot(gs[1])

# =================== left: the textbook construction (overview) ===================
PTOP = 640.0
pg = np.geomspace(1000.0, PTOP, 300)
for Tc in range(-40, 50, 10):  # isotherms
    ax0.plot(sx(Tc + 273.15, pg), pg, color=GRID, lw=0.6, zorder=0)
for th in range(290, 380, 10):  # dry adiabats
    ax0.plot(sx(th * (pg / 1000.0) ** KD, pg), pg, color=GRID, lw=0.6, zorder=0)
for r in [4, 8, 12, 16, 20]:  # mixing-ratio lines
    ax0.plot(sx([tsat(p, r * 1e-3) for p in pg], pg), pg, color=GRID, lw=0.6, ls=(0, (4, 3)), zorder=0)

pb = np.geomspace(PP, P_STAR, 200)
pa = np.geomspace(P_STAR, PTOP, 200)
ax0.plot(sx([t_unsat(p) for p in pb], pb), pb, color=BLUE, lw=2.2)
ax0.plot(sx([t_moist(p) for p in pa], pa), pa, color=BLUE, lw=2.2)
ax0.plot(sx([tsat(p) for p in pb], pb), pb, color=AQUA, lw=1.8, ls=(0, (5, 3)))
ax0.plot(sx(TP, PP), PP, "o", color=INK, ms=6, zorder=5)
ax0.plot(sx(TD, PP), PP, "o", color=INK, ms=6, zorder=5)
ax0.plot(sx(T_LCL, P_STAR), P_STAR, "o", color=INK, ms=6, mfc="white", mew=1.5, zorder=5)
ax0.annotate(r"parcel $T$", (sx(TP, PP), PP), xytext=(6, 8), textcoords="offset points", color=INK, fontsize=9)
ax0.annotate("dewpoint", (sx(TD, PP), PP), xytext=(-8, 8), textcoords="offset points", color=INK,
             fontsize=9, ha="right")
ax0.text(sx(t_unsat(925), 925) + 0.6, 925, "dry\nadiabat", color=INK, fontsize=9, va="center")
ax0.text(sx(tsat(925), 925) - 0.6, 925, "mixing-ratio\nline", color=INK, fontsize=9, va="center", ha="right")
ax0.text(sx(t_moist(720), 720) + 0.6, 720, "moist\nadiabat", color=INK, fontsize=9, va="center")
ax0.annotate("LCL", (sx(T_LCL, P_STAR), P_STAR), xytext=(-12, 0), textcoords="offset points",
             ha="right", va="center", color=INK, fontsize=9, fontweight="bold")

LEVELS = np.array([975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 725, 700, 650], dtype=float)
lev_T = np.array([t_unsat(p) if p >= P_STAR else t_moist(p) for p in LEVELS])
ax0.plot(sx(lev_T, LEVELS), LEVELS, "o", color=INK, ms=3.6, zorder=6)
ax0.annotate("dots: sounding levels,\nthe only pressures where\ncape() evaluates the parcel",
             (sx(lev_T[7], LEVELS[7]), LEVELS[7]), xytext=(21.6, 787.0), textcoords="data",
             color=INK, fontsize=8.8, ha="left", va="center", linespacing=1.3,
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=3))
ax0.set_yscale("log")
ax0.set_ylim(1000, PTOP)
yt = [1000, 950, 900, 850, 800, 750, 700, 650]
ax0.set_yticks(yt)
ax0.set_yticklabels([str(v) for v in yt])
ax0.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax0.set_xlim(8, 38)
ax0.set_xticks([])
ax0.set_ylabel("pressure (hPa)", color=INK2)
ax0.tick_params(colors=INK2, labelsize=8.5)
ax0.set_title("Textbook parcel ascent (skew-T)", loc="left", fontsize=10.5, color=INK)

# =================== right: the cloud base, magnified ===================
ZB, ZT = 863.0, 836.0
pz = np.geomspace(ZB, ZT, 1200)
XL = sx(T_LCL, P_STAR)
x_lo, x_hi = XL - 1.85, XL + 1.55

ax1.axhspan(P_STAR, P_EMP, color=ORANGE, alpha=0.13, lw=0, zorder=0)
ax1.axhline(P_STAR, color=INK2, lw=0.8, zorder=1)
ax1.axhline(P_EMP, color=ORANGE, lw=1.0, zorder=1)
ax1.axhline(850.0, color=INK, lw=1.0, ls=(0, (6, 3)), zorder=1)
RX = x_hi - 0.04
ax1.text(RX, P_STAR - 0.2, f"true LCL, {P_STAR:.1f} hPa (exact)",
         color=INK, fontsize=8.6, ha="right", va="bottom")
ax1.text(RX, 850.0 - 0.2, "sounding level, 850 hPa", color=INK, fontsize=8.6, ha="right", va="bottom",
         fontweight="bold")
ax1.text(RX, P_EMP - 0.2, f"e_pLCL, {P_EMP:.1f} hPa (empirical formula)", color=INK, fontsize=8.6,
         ha="right", va="bottom")

# reference curves: the parcel's saturation line (phase boundary) and the moist adiabat below cloud base
ax1.plot(sx([tsat(p) for p in pz], pz), pz, color=AQUA, lw=1.8, ls=(0, (5, 3)), zorder=2)
pzb = pz[pz >= P_STAR]
ax1.plot(sx([t_moist(p) for p in pzb], pzb), pzb, color=INK2, lw=1.0, ls=(0, (1, 2)), zorder=2)

# after (#107): one conserved S, switch where S = s_sat(p)
new_T = np.array([t_unsat(p) if p >= P_STAR else t_moist(p) for p in pz])
ax1.plot(sx(new_T, pz), pz, color=BLUE, lw=3.0, zorder=3, solid_capstyle="round")

# before: dry Poisson until e_pLCL, then the saturated solver
pzo1 = pz[pz >= P_EMP]
pzo2 = pz[pz < P_EMP]
old1 = TP * (pzo1 / PP) ** KD
old2 = np.array([t_moist(p) for p in pzo2])
ax1.plot(sx(old1, pzo1), pzo1, color=ORANGE, lw=1.8, ls=(0, (4, 2)), zorder=4)
ax1.plot(sx(old2, pzo2), pzo2, color=ORANGE, lw=1.8, ls=(0, (4, 2)), zorder=4)
xj0, xj1 = sx(TP * (P_EMP / PP) ** KD, P_EMP), sx(t_moist(P_EMP), P_EMP)
ax1.annotate("", xy=(xj1, P_EMP), xytext=(xj0, P_EMP),
             arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8, shrinkA=0, shrinkB=0), zorder=4)
ax1.text(0.5 * (xj0 + xj1), P_EMP + 0.35, "jump", color=INK, fontsize=9, ha="center", va="top")

# what cape() actually uses at the 850 hPa sounding level
tn850, to850 = t_unsat(850.0), t_moist(850.0)
rg_old = U.rv(U.es_cc(to850 - 273.15), 850.0)
ax1.plot(sx(tn850, 850.0), 850.0, "o", color=BLUE, ms=9, mec="white", mew=1.5, zorder=6)
ax1.plot(sx(to850, 850.0), 850.0, "X", color=ORANGE, ms=10, mec="white", mew=1.2, zorder=6)
ax1.plot(XL, P_STAR, "o", color=INK, ms=7, mfc="white", mew=1.5, zorder=6)

ax1.text(XL - 0.06, 837.6, r"moist adiabat (constant $S$)", color=INK, fontsize=9, ha="right", va="center")
ax1.text(x_lo + 0.08, 0.5 * (P_STAR + 850.0),
         "shaded: between e_pLCL and the true LCL, the old\n"
         "code treats the parcel as saturated, but it is not",
         color=INK, fontsize=8.8, ha="left", va="center", style="italic", linespacing=1.35)
tx, ty = x_lo + 0.08, 856.9
ax1.text(tx, ty,
         "what cape() gets at the 850 hPa sounding level:\n"
         "\u25cf  after #107: unsaturated, as it should be\n"
         f"\u00d7  before: {tn850 - to850:.2f} K too cold, and holds\n"
         f"    {rg_old * 1e3:.2f} g/kg vapor > {RP * 1e3:.2f} g/kg total water\n"
         "    (negative cloud water)",
         color=INK, fontsize=8.6, ha="left", va="center", linespacing=1.45)
ax1.annotate("", xy=(sx(to850, 850.0), 850.0), xytext=(XL - 0.27, 854.75),
             arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=5))
pl = 843.6
ax1.text(sx(tsat(pl), pl) + 0.1, pl, "saturation line of the\nparcel's water, $r = r_{\\mathrm{p}}$",
         color=INK, fontsize=9, va="center", ha="left")
pl = 862.0
xa = sx(tsat(pl), pl)
ax1.text(xa - 0.1, pl, r"$\leftarrow$ saturated side", color=INK2, fontsize=8.5, va="center", ha="right")
ax1.text(xa + 0.1, pl, r"unsaturated side $\rightarrow$", color=INK2, fontsize=8.5, va="center", ha="left",
         bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=5)
pl = 860.0
ax1.text(sx(t_unsat(pl), pl) + 0.1, pl, "unsaturated adiabat", color=INK, fontsize=9, va="center")

ax1.set_yscale("log")
ax1.set_ylim(ZB, ZT)
yt = [860, 855, 850, 845, 840]
ax1.set_yticks(yt)
ax1.set_yticklabels([str(v) for v in yt])
ax1.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax1.set_xlim(x_lo, x_hi)
ax1.set_xticks([])
ax1.tick_params(colors=INK2, labelsize=8.5)
ax1.set_title("Cloud base, magnified: parcel temperature vs. pressure (real values)",
              loc="left", fontsize=10.5, color=INK)
ax1.set_xlabel(r"$\leftarrow$ colder        temperature (skewed)        warmer $\rightarrow$", color=INK2, fontsize=8.5)
ax0.set_xlabel(r"$\leftarrow$ colder        temperature (skewed)        warmer $\rightarrow$", color=INK2, fontsize=8.5)

# legend (identity is never colour-alone: line style + marker differ too)
from matplotlib.lines import Line2D

handles = [
    Line2D([], [], color=ORANGE, lw=1.8, ls=(0, (4, 2)), marker="X", ms=8, mec="white",
           label="before #107: switch at e_pLCL"),
    Line2D([], [], color=BLUE, lw=3.0, marker="o", ms=7, mec="white",
           label=r"after #107: switch where $S = s_{\mathrm{sat}}(p)$"),
    Line2D([], [], color=INK2, lw=1.0, ls=(0, (1, 2)), label="moist adiabat continued below cloud base"),
]
ax1.legend(handles=handles, loc="upper right", fontsize=9, frameon=True, framealpha=0.95, edgecolor="#cccccc")

# zoom box + connectors
rx0, rx1 = x_lo, x_hi
ax0.add_patch(Rectangle((rx0, ZT), rx1 - rx0, ZB - ZT, fill=False, ec=INK2, lw=0.9, zorder=6))
for (xa, ya), (xb, yb) in [((rx1, ZT), (x_lo, ZT)), ((rx1, ZB), (x_lo, ZB))]:
    fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), "data", "data", axesA=ax0, axesB=ax1,
                                   color=INK2, lw=0.7, ls=(0, (2, 2))))

fig.suptitle("cape() switches the lifted parcel to the moist adiabat at an estimated LCL, not where it saturates",
             x=0.06, ha="left", fontsize=12.5, color=INK, fontweight="bold")
fig.text(0.06, 0.905,
         "PR #107 switches exactly where the parcel's conserved entropy reaches saturation: "
         "the path is continuous and cloud water is never negative.",
         fontsize=10, color=INK)
fig.text(
    0.06, 0.04,
    "Curves: the parcel temperature each version would assign at any pressure. cape() only reads them at sounding levels (dots, left); 850 hPa is the one in view.\n"
    "Before: dry-air adiabat up to the empirical e_pLCL, then the saturated solution for the same entropy $S$. A sounding level inside the shaded band gets the saturated value (\u00d7).\n"
    "The band moves with the parcel's launch state. Whenever an edge crosses a sounding level, that level's value flips between the two branches and CAPE jumps.\n"
    "After: one conserved $S$ throughout, switching exactly at the true LCL, so values change continuously. (Below cloud base it also uses moist air's exponent: 0.3%, too small to see.)\n"
    f"Arabian Sea column (20N 72.5E, March), parcel lifted from {PP} hPa, chosen because its {P_EMP - P_STAR:.1f} hPa band is among the widest in the MERRA-2 sample (median 1.75 hPa).",
    fontsize=8.5, color=INK2, va="bottom", linespacing=1.45,
)
fig.savefig(OUT, dpi=180)
print("p* =", P_STAR, " e_pLCL =", P_EMP, " dT850 =", tn850 - to850, " rg_old =", rg_old)
