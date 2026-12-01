# Emanuel 2017 reference comparison

The MERRA2 2004 grid contains 126,144 cells. 54,596 have SST above 5 °C and a complete sounding. The instrumented Octave run reproduced all four native outputs, including missingness, on every cell. Independent v1.5.0 and upstream main runs agreed on all five Python outputs.

Absolute differences below use mutually finite values where both implementations returned IFL=1. Each triplet gives PMIN (hPa), VMAX (m/s) and TO (K), in that order.

| Python configuration | Both successful | Median absolute difference | Maximum absolute difference | Raw IFL disagreements on complete warm inputs |
|---|---:|---|---|---:|
| release | 54,534 | 0.00482076 / 0.00525614 / 0.00414639 | 0.483375 / 2.00485 / 10.2132 | 62 |
| main | 54,534 | 0.00482076 / 0.00525614 / 0.00414639 | 0.483375 / 2.00485 / 10.2132 | 62 |
| stop_02 | 54,530 | 0.00443416 / 0.00487183 / 0.00110153 | 0.384032 / 0.227387 / 10.2132 | 66 |
| matched | 54,534 | 0 / 0 / 0 | 0 / 0 / 0 | 62 |

The following counts use the case bitmask. A cell can respond to both controlled changes.

| Mechanism | Cells |
|---|---:|
| masked sst | 42,936 |
| cold sst | 27,937 |
| incomplete warm | 675 |
| pressure stopping | 21,567 |
| outer epsilon | 52,976 |
| no star lnb | 1,560 |
| iteration limit | 62 |
| finite residual within tolerance | 0 |
| unresolved | 0 |

All 62 complete warm reference failures reached iteration 201. The last pressure step spans 0.2086–0.3319 hPa. The return to the pressure two iterations earlier is within 6.8e-13 hPa. 61 cycles cross a sounding level and change JMIN.

The focused run contains 32 cases. Counts below compare each implementation branch with its immediate parent on the same inputs. PI and CAPE retain their respective native output order in the case records.

| One-commit intervention | Cases with a changed native tuple |
|---|---:|
| max_work | 6 / 32 |
| first_layer | 25 / 32 |
| log_pressure | 27 / 32 |

See [the investigation](README.md) for controlled examples, units, exclusions and reproduction commands.
