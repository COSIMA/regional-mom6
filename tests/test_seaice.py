import numpy as np
import pytest
import xarray as xr

from regional_mom6.topo import Topo

## The model domain of `simple_experiment`: 5 W to 5 E, 0 to 10 N, all ocean
LAND = (2.0, 4.0)  # longitudes of a land strip in the source only
ICE_FREE_SOUTH_OF = 2.0  # source has no sea-ice values south of this (ice-free ocean)


def conc_field(lat):
    return 0.5 + 0.04 * lat


def make_source(percent=False):
    """A global 1 degree source from 0.5 to 359.5 E (so 5 W-5 E crosses its seam), with the
    sea-ice fields empty over a land strip and over ice-free ocean, as in GLORYS."""
    lon = np.arange(0.5, 360, 1.0)
    lat = np.arange(-9.5, 20, 1.0)
    lon2, lat2 = np.meshgrid(lon, lat)
    land = (lon2 > LAND[0]) & (lon2 < LAND[1])
    ice_free = lat2 < ICE_FREE_SOUTH_OF
    conc = np.where(land | ice_free, np.nan, conc_field(lat2))
    thick = np.where(land | ice_free, np.nan, 2.0)
    ssh = np.where(land, np.nan, 0.1)
    coords = {"time": [0.0], "latitude": lat, "longitude": lon}
    dims = ("time", "latitude", "longitude")
    return xr.Dataset(
        {
            "siconc": (
                dims,
                conc[None] * (100 if percent else 1),
                {"units": "%" if percent else "1"},
            ),
            "sithick": (dims, thick[None], {"units": "m"}),
            "snow": (dims, 0.1 * thick[None], {"units": "m"}),
            "zos": (dims, ssh[None], {"units": "m"}),
        },
        coords=coords,
    )


VARNAMES = {
    "xh": "longitude",
    "yh": "latitude",
    "time": "time",
    "concentration": "siconc",
    "thickness": "sithick",
}


@pytest.fixture
def expt(simple_experiment):
    topo = Topo(simple_experiment.m6f_hgrid, min_depth=10.0, git=False)
    topo.set_flat(1000.0)
    simple_experiment.m6f_bathymetry = topo
    return simple_experiment


def model_points(expt):
    t = expt.hgrid
    return t["x"].values[1::2, 1::2], t["y"].values[1::2, 1::2]


@pytest.mark.parametrize("percent", [False, True])
def test_setup_sea_ice_initial_condition(expt, tmp_path, percent):
    """Concentration and ice mass as SIS2 reads them; values across the source's seam at
    0 E; land filled from its neighbours and empty ocean set to no ice (with the mask).
    """
    path = tmp_path / "seaice_src.nc"
    make_source(percent).to_netcdf(path)

    out = expt.setup_sea_ice_initial_condition(
        path, VARNAMES | {"snow_thickness": "snow"}, source_ocean_mask="zos"
    )

    assert out == expt.mom_input_dir / "init_seaice.nc"
    ds = xr.open_dataset(out)
    lon, lat = model_points(expt)
    assert ds["conc_ice"].shape == lon.shape
    assert "time" not in ds.dims
    conc = ds["conc_ice"].values
    ice = lat > ICE_FREE_SOUTH_OF + 0.5
    ## Everywhere north of the ice edge, including across 0 E and over the source's land
    np.testing.assert_allclose(conc[ice], conc_field(lat[ice]), atol=0.02)
    assert (conc[lat < ICE_FREE_SOUTH_OF - 0.5] == 0).all()
    np.testing.assert_allclose(ds["mH_ice"].values[ice], 2.0 * 905.0)
    np.testing.assert_allclose(ds["mH_snow"].values[ice], 0.2 * 330.0)
    assert (ds["mH_ice"].values[conc == 0] == 0).all()
    assert ds["mH_ice"].attrs["units"] == "kg m-2"


def test_setup_sea_ice_initial_condition_without_mask(expt, tmp_path):
    """Without a mask, every empty point counts as no ice: the land strip of the source
    gives no ice on the model grid, and there is no snow variable unless asked for."""
    ds = expt.setup_sea_ice_initial_condition(make_source(), VARNAMES)
    ds = xr.open_dataset(ds)
    lon, lat = model_points(expt)
    conc = ds["conc_ice"].values
    under_land = (lon > LAND[0] + 0.6) & (lon < LAND[1] - 0.6) & (lat > 4)
    assert (conc[under_land] == 0).all()
    assert "mH_snow" not in ds


def test_setup_sea_ice_initial_condition_needs_names(expt):
    with pytest.raises(ValueError, match="thickness"):
        expt.setup_sea_ice_initial_condition(
            make_source(),
            {"xh": "longitude", "yh": "latitude", "concentration": "siconc"},
        )
