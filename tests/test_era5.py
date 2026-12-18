import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from regional_mom6 import experiment
from regional_mom6.regional_mom6 import ARCO_ERA5_NAMES, open_arco_era5

## ERA5 short names and the variable names inside the files of each field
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
VALUES = {
    "2t": 280.0,
    "10u": 5.0,
    "10v": -3.0,
    "sp": 1.0e5,
    "2d": 275.0,
    "msdwswrf": 100.0,
    "msdwlwrf": 300.0,
    "lsrr": 1.0e-5,
    "crr": 2.0e-5,
    "lssfr": 3.0e-6,
    "csfr": 4.0e-6,
}


def fake_era5(times):
    """A coarse global ERA5-like dataset (latitude decreasing, longitude 0 to 359), keyed by
    ERA5 short name, with values that vary in time, latitude and longitude."""
    lat = np.arange(90.0, -91.0, -1.0)
    lon = np.arange(0.0, 360.0, 1.0)
    pattern = (
        np.arange(times.size)[:, None, None] * 1e-3
        + np.cos(np.deg2rad(lat))[None, :, None]
        + np.sin(np.deg2rad(lon))[None, None, :]
    )
    return {
        fname: xr.DataArray(
            (value * (1 + 1e-2 * pattern)).astype("float32"),
            dims=("time", "latitude", "longitude"),
            coords={"time": times, "latitude": lat, "longitude": lon},
        )
        for fname, value in VALUES.items()
    }


def fake_experiment(tmp_path, name, date_range):
    folder = tmp_path / name
    folder.mkdir()
    return SimpleNamespace(
        date_range=date_range,
        longitude_extent=(-20.0, 30.0),
        latitude_extent=(50.0, 70.0),
        mom_input_dir=folder,
    )


def test_setup_era5_arco_matches_files(tmp_path, monkeypatch):
    pytest.importorskip("zarr")
    date_range = [dt.datetime(2000, 1, 1, 0), dt.datetime(2000, 1, 2, 0)]
    ## The store holds more hours than date_range, as ARCO-ERA5 does
    store_times = pd.date_range("1999-12-31T00", "2000-01-03T00", freq="h")
    era5 = fake_era5(store_times)

    ## ARCO-ERA5 layout: one zarr store, long variable names
    store = tmp_path / "arco.zarr"
    xr.Dataset({ARCO_ERA5_NAMES[f]: da for f, da in era5.items()}).to_zarr(
        store, consolidated=True
    )
    monkeypatch.setattr(
        "regional_mom6.regional_mom6.open_arco_era5",
        lambda date_range: open_arco_era5(date_range, store=str(store)),
    )

    ## File layout: era5_path/<short name>/<year>/<short name>*.nc, only the hours
    ## of date_range, times in hours since 1900 as in ERA5
    era5_path = tmp_path / "era5"
    in_range = (store_times >= date_range[0]) & (store_times <= date_range[1])
    for fname, da in era5.items():
        folder = era5_path / fname / "2000"
        folder.mkdir(parents=True)
        ds = da.isel(time=in_range).to_dataset(name=VARIABLE_NAMES[fname])
        ds.time.encoding["units"] = "hours since 1900-01-01"
        ds.to_netcdf(folder / f"{fname}_era5_oper_sfc_20000101-20000131.nc")

    from_files = fake_experiment(tmp_path, "files", date_range)
    from_arco = fake_experiment(tmp_path, "arco", date_range)
    experiment.setup_era5(from_files, era5_path)
    experiment.setup_era5(from_arco, source="arco")

    written = sorted(p.name for p in from_files.mom_input_dir.glob("*.nc"))
    assert written == sorted(p.name for p in from_arco.mom_input_dir.glob("*.nc"))
    assert "tsfr_ERA5.nc" in written and "trr_ERA5.nc" in written
    for name in written:
        a = xr.open_dataset(from_files.mom_input_dir / name, decode_times=False)
        b = xr.open_dataset(from_arco.mom_input_dir / name, decode_times=False)
        assert a.time.size == 25
        assert a.time.attrs["units"] == "hours since 2000-01-01 00:00:00"
        xr.testing.assert_allclose(a, b)


def test_setup_era5_rejects_unknown_source(tmp_path):
    expt = fake_experiment(tmp_path, "x", [dt.datetime(2000, 1, 1)] * 2)
    with pytest.raises(ValueError, match="source"):
        experiment.setup_era5(expt, source="cds")
    with pytest.raises(ValueError, match="era5_path"):
        experiment.setup_era5(expt)
