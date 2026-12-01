# MATLAB/Python PI comparison

The full reference run reads the tracked MERRA2 monthly means from
`data/sample_data.nc` in month, latitude, longitude order. It sends identical
binary64 SST, MSL, P, T and humidity values to the interpreter. The historical
preprocessor stored specific humidity in g/kg and used it directly as an
approximation to mixing ratio. Both implementations receive those stored
numbers. PI takes Celsius, hPa and g/kg. Direct CAPE calls take kelvin, hPa and
kg/kg. All profiles start at the highest pressure.

```sh
pixi install --locked -e octave -e test-xarray-latest
pixi run --locked -e test-xarray-latest python reference/sample.py official.npz --jobs 4
```

The archive contains the native four outputs in PMIN, VMAX, TO, IFL order,
the three coordinate axes and the two input digests. Land cells with identical
inputs share a measured reference call. Other profiles are batched in separate
Octave processes. Each batch has a ten-minute timeout.
