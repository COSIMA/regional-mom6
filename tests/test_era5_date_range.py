import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from regional_mom6 import experiment

## ERA5 short names and the variable names inside their files
VARIABLE_NAMES = {
    "2t": "t2m",
    "10u": "u10",
    "10v": "v10",
    "sp": "sp",
    "2d": "d2m",
    "msdwswrf": "msdwswrf",
    "msdwlwrf": "msdwlwrf",
    "lsrr": "lsrr",
    "crr": "crr",
    "lssfr": "lssfr",
    "csfr": "csfr",
}


def write_era5_files(era5_path, times):
    """Write ERA5-like files in the layout setup_era5 reads, one file per field and
    month, with the hour count since the first time as the value everywhere."""
    lat = np.arange(90.0, -91.0, -5.0)
    lon = np.arange(0.0, 360.0, 5.0)
    hours = np.arange(times.size, dtype="float32")
    data = np.broadcast_to(hours[:, None, None], (times.size, lat.size, lon.size))
    for fname, vname in VARIABLE_NAMES.items():
        value = data + (1.0e5 if fname == "sp" else 270.0 if fname == "2d" else 0.0)
        da = xr.DataArray(
            value,
            dims=("time", "latitude", "longitude"),
            coords={"time": times, "latitude": lat, "longitude": lon},
        )
        for (year, month), part in by_month(da):
            folder = era5_path / fname / str(year)
            folder.mkdir(parents=True, exist_ok=True)
            ds = part.to_dataset(name=vname)
            ds.time.encoding["units"] = "hours since 1900-01-01 00:00:00.0"
            ds.to_netcdf(folder / f"{fname}_era5_oper_sfc_{year}{month:02d}01.nc")


def by_month(da):
    """Yield ((year, month), data of that month)."""
    index = pd.DatetimeIndex(da.time.values)
    for year, month in sorted(set(zip(index.year, index.month))):
        yield (year, month), da.isel(time=(index.year == year) & (index.month == month))


def test_setup_era5_writes_only_date_range(tmp_path):
    ## Files hold whole months; the run starts on 31 Jan at 06:00
    times = pd.date_range("2000-01-01T00", "2000-02-29T23", freq="h")
    write_era5_files(tmp_path / "era5", times)
    start, end = dt.datetime(2000, 1, 31, 6), dt.datetime(2000, 2, 1, 6)
    expt = SimpleNamespace(
        date_range=[start, end],
        longitude_extent=(-20.0, 30.0),
        latitude_extent=(50.0, 70.0),
        mom_input_dir=tmp_path,
    )

    experiment.setup_era5(expt, tmp_path / "era5")

    t2m = xr.open_dataset(tmp_path / "2t_ERA5.nc", decode_times=False).t2m
    assert t2m.time.size == 25
    assert t2m.time.attrs["units"] == "hours since 2000-01-31 06:00:00"
    ## Record 0 holds the data of date_range[0], record 24 those of date_range[1]
    first = (np.datetime64(start) - times[0].to_datetime64()) // np.timedelta64(1, "h")
    np.testing.assert_array_equal(t2m.isel(time=0), first)
    np.testing.assert_array_equal(t2m.isel(time=24), first + 24)


def test_setup_era5_raises_without_data_in_date_range(tmp_path):
    times = pd.date_range("2000-01-01T00", "2000-01-02T23", freq="h")
    write_era5_files(tmp_path / "era5", times)
    expt = SimpleNamespace(
        date_range=[dt.datetime(2000, 1, 5), dt.datetime(2000, 1, 6)],
        longitude_extent=(-20.0, 30.0),
        latitude_extent=(50.0, 70.0),
        mom_input_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="No 2t data"):
        experiment.setup_era5(expt, tmp_path / "era5")
