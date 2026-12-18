from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from regional_mom6.topo import Topo

## The model domain of `simple_experiment`: 5 W to 5 E, 0 to 10 N, all ocean


def m2_east(lon):
    """M2 amplitude (cm/s): changes by up to 2.6 cm/s per degree near 0 E."""
    return 10.0 + 5.0 * np.sin(np.deg2rad(30.0 * lon))


def make_tpxo(path):
    """A global 1 degree TPXO-like velocity file (0.5 to 359.5 E, so 5 W-5 E crosses its
    seam) with 10 constituents: M2 east varying with longitude (`m2_east`), 5 cm/s north in
    K1, a large MM that must be left out, and land (amplitude 0) in a strip at 2-4 E."""
    lon = np.arange(0.5, 360, 1.0)
    lat = np.arange(-89.5, 90, 1.0)
    lon2, lat2 = np.meshgrid(lon, lat, indexing="ij")  # TPXO: (nx, ny)
    land = (lon2 > 2) & (lon2 < 4)
    ua = np.zeros((10,) + lon2.shape, dtype="float32")
    va = np.zeros_like(ua)
    ua[0] = m2_east(lon2 - 0.5)
    va[4] = 5.0  # K1
    ua[8] = 100.0  # MM
    ua[:, land] = 0.0
    va[:, land] = 0.0
    xr.Dataset(
        {
            "ua": (("nc", "nx", "ny"), ua, {"units": "cm/s"}),
            "va": (("nc", "nx", "ny"), va, {"units": "cm/s"}),
            "lon_u": (("nx", "ny"), lon2 - 0.5),
            "lat_u": (("nx", "ny"), lat2),
            "lon_v": (("nx", "ny"), lon2),
            "lat_v": (("nx", "ny"), lat2 - 0.5),
        }
    ).to_netcdf(path)
    return path


@pytest.fixture
def expt(simple_experiment):
    topo = Topo(simple_experiment.m6f_hgrid, min_depth=10.0, git=False)
    topo.set_flat(1000.0)
    simple_experiment.m6f_bathymetry = topo
    return simple_experiment


def test_setup_tidal_mixing(expt, tmp_path):
    """tideamp from the chosen constituents in both directions, across the source's seam
    and over its land; h2 as given."""
    shape = (expt.m6f_hgrid.ny, expt.m6f_hgrid.nx)
    h2 = np.full(shape, 400.0)
    h2[0, 0] = -1.0  # rounding in a variance: clipped to 0

    path = expt.setup_tidal_mixing(make_tpxo(tmp_path / "u_tpxo.nc"), roughness=h2)

    assert path == expt.mom_input_dir / "tidal_amplitude.nc"
    ds = xr.open_dataset(path)
    assert ds["tideamp"].shape == shape
    lon = expt.hgrid["x"].values[1::2, 1::2]
    expected = np.hypot(0.01 * m2_east(lon), 0.05)
    away_from_land = (lon < 0.9) | (lon > 4.6)  # one source cell from land
    np.testing.assert_allclose(
        ds["tideamp"].values[away_from_land], expected[away_from_land], atol=0.002
    )
    ## Next to and over the source's land: the nearest ocean value, not 0
    assert (ds["tideamp"].values[~away_from_land] > 0.05).all()
    assert ds["h2"].values[0, 0] == 0
    assert (ds["h2"].values[1:] == 400).all()
    assert ds["tideamp"].attrs["units"] == "m s-1"
    assert ds["h2"].attrs["units"] == "m2"


def test_setup_tidal_mixing_h2_from_cell_statistics(expt, tmp_path):
    shape = (expt.m6f_hgrid.ny, expt.m6f_hgrid.nx)
    ## As left by setup_bathymetry(depth_method="stats")
    stats = xr.Dataset(
        {
            "D_mean": (("ny", "nx"), np.full(shape, 1000.0)),
            "D2_mean": (("ny", "nx"), np.full(shape, 1000.0**2 + 900.0)),
        }
    )
    expt.m6f_bathymetry.src = SimpleNamespace(stats=stats)
    path = expt.setup_tidal_mixing(
        make_tpxo(tmp_path / "u_tpxo.nc"), tidal_constituents=["M2"]
    )
    ds = xr.open_dataset(path)
    np.testing.assert_allclose(ds["h2"].values, 900.0)
    lon = expt.hgrid["x"].values[1::2, 1::2]
    away_from_land = (lon < 0.9) | (lon > 4.6)  # one source cell from land
    np.testing.assert_allclose(
        ds["tideamp"].values[away_from_land],
        0.01 * m2_east(lon[away_from_land]),
        atol=0.002,
    )


def test_setup_tidal_mixing_needs_roughness(expt, tmp_path):
    assert expt.m6f_bathymetry.stats is None  # a flat topography has no statistics
    with pytest.raises(ValueError, match="depth_method='stats'"):
        expt.setup_tidal_mixing(make_tpxo(tmp_path / "u_tpxo.nc"))
