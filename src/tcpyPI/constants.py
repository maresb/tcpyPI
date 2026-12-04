# Constants file supporting tcpyPI: Potential Intensity Calculation in Python
#
# Last updated 5/14/20
# 

#
#   ***  Define constants   ***
#

# Thermodynamic Constants
CPD=1005.7       # [J/kg.K] Specific heat of dry air at constant pressure
CPV=1870.0       # [J/kg.K] Specific heat of water vapor at constant pressure
# CL is Emanuel's modified value, as in pcmin.m, not the physical specific heat of
# liquid water (about 4190 J/kg.K). It sets the temperature dependence of the latent
# heat in utilities.Lv, and is kept so that results stay consistent with BE02, pcmin.m
# and the published validation. On the tracked sample (MERRA-2, 2004; the 24,331
# columns with VMAX > 40 m/s), the physical value raises VMAX by 2.2 m/s (3.7%) on
# average, by up to 8.1 m/s, and lowers PMIN by 6.8 hPa on average.
#CL=4190.0       # [J/kg.K] Specific heat of liquid water
CL=2500.0        # [J/kg.K] Modified specific heat of liquid water
CPVMCL=CPV-CL
RV=461.5         # [J/kg.K] gas constant of water vapor
RD=287.04        # [J/kg.K] gas constant of dry air
EPS=RD/RV        # [unitless] epsilon, the ratio of gas constants
ALV0=2.501e6     # [J/kg] latent heat of vaporization at 0 degrees C

# pLCL Empirical Parameters
A=1669.0
B=122.0

# PI Auxiliaries
b=2.0        # Exponent for estimating azimuthal velocity in the eye, V=V_m(r/r_m)**b (Emanuel 1995, EQN. 25)
ptop=50      # Pressure below which sounding is ignored (hPa)