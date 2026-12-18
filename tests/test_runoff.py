import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from regional_mom6 import experiment
from regional_mom6 import runoff as rof


def small_grid():
    """A 0.1 degree grid at 60-62 N, 0-3 E: land west of 1 E, ocean east of it."""
    lon, lat = np.meshgrid(np.arange(0.05, 3.0, 0.1), np.arange(60.05, 62.0, 0.1))
    area = (6371e3 * np.deg2rad(0.1)) ** 2 * np.cos(
        np.deg2rad(lat)
    )  # m2, close enough for the test
    ocean = lon > 1.0
    return lon, lat, area, ocean


def point_discharge(lon, lat, values, times):
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims=("time", "point"),
        coords={
            "time": times,
            "lon": ("point", np.asarray(lon, dtype=float)),
            "lat": ("point", np.asarray(lat, dtype=float)),
        },
        attrs={"units": "kg s-1"},
    )


def total(flux, area):
    return (flux * area).sum(("ny", "nx")).values


def test_route_discharge_lands_on_nearest_ocean_cell_and_conserves_mass():
    lon, lat, area, ocean = small_grid()
    times = pd.date_range("2000-01-01", periods=2, freq="D")
    q = point_discharge([0.92, 0.5], [61.03, 60.5], [[1e6, 2e6], [3e6, 4e6]], times)

    flux, routing = rof.route_discharge(q, lon, lat, area, ocean)

    np.testing.assert_allclose(total(flux, area), [3e6, 7e6], rtol=1e-6)
    assert (flux.values[:, ~ocean] == 0).all()
    ## The first point lands on the ocean cell next to it, the second (0.5 degrees
    ## inland, within 50 km) on the coastal cell at its latitude
    for (x, y), q0 in (((1.05, 61.05), 1e6), ((1.05, 60.55), 2e6)):
        j, i = np.unravel_index(np.argmin(abs(lon - x) + abs(lat - y)), lon.shape)
        np.testing.assert_allclose(flux.values[0, j, i] * area[j, i], q0, rtol=1e-6)


def test_route_discharge_spreads_over_cells():
    lon, lat, area, ocean = small_grid()
    times = pd.date_range("2000-01-01", periods=1)
    q = point_discharge([0.95], [61.0], [[1e6]], times)

    flux, routing = rof.route_discharge(
        q, lon, lat, area, ocean, spread_radius_km=30, max_cells=8
    )

    assert np.count_nonzero(flux.values[0]) == 8
    assert (flux.values[0][~ocean] == 0).all()
    np.testing.assert_allclose(total(flux, area), [1e6], rtol=1e-6)


def test_route_discharge_keeps_points_far_inland_and_drops_points_outside(capsys):
    lon, lat, area, ocean = small_grid()
    times = pd.date_range("2000-01-01", periods=1)
    ## 1 km from the ocean; 50 km inland (on the grid's land); 3 degrees east of the grid
    q = point_discharge([0.95, 0.05, 6.0], [61.0, 61.0, 61.0], [[1e6, 5e6, 7e6]], times)

    flux, routing = rof.route_discharge(q, lon, lat, area, ocean)

    np.testing.assert_allclose(total(flux, area), [6e6], rtol=1e-6)
    out = capsys.readouterr().out
    assert "2 of 3 points put on the grid; 1 outside the grid dropped" in out
    assert "moved farthest to the ocean: 1 5" in out


def test_route_discharge_max_distance(capsys):
    lon, lat, area, ocean = small_grid()
    times = pd.date_range("2000-01-01", periods=1)
    q = point_discharge([0.95, 0.05], [61.0, 61.0], [[1e6, 5e6]], times)

    flux, routing = rof.route_discharge(q, lon, lat, area, ocean, max_distance_km=20)

    np.testing.assert_allclose(total(flux, area), [1e6], rtol=1e-6)
    assert "1 farther than 20 km from the ocean dropped" in capsys.readouterr().out


def test_geus_solid_discharge_in_kg_per_second(tmp_path):
    times = pd.to_datetime(["1996-01-01", "1996-04-15"])
    ds = xr.Dataset(
        {
            "discharge": (
                ("gate", "time"),
                np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"),
                {"units": "Gt yr-1"},
            ),
            "mean_lon": ("gate", np.array([-50.0, -30.0], dtype="float32")),
            "mean_lat": ("gate", np.array([69.0, 68.0], dtype="float32")),
        },
        coords={"gate": [1, 2], "time": times},
    )
    ds.to_netcdf(tmp_path / "gate.nc")

    q = rof.geus_solid_discharge(tmp_path / "gate.nc")

    assert q.dims == ("time", "point")
    assert q.attrs["units"] == "kg s-1"
    np.testing.assert_allclose(
        q.isel(time=0), np.array([1.0, 3.0]) * 1e12 / (365.25 * 86400)
    )
    np.testing.assert_allclose(q.lon, [-50.0, -30.0])


def test_select_times_keeps_one_record_either_side():
    times = pd.date_range("2000-01-01", periods=10, freq="5D")
    q = point_discharge([1.5], [61.0], np.ones((10, 1)), times)

    kept = rof.select_times(q, dt.datetime(2000, 1, 12), dt.datetime(2000, 1, 20))

    assert list(kept.time.values) == list(times[2:5].values)
    with pytest.raises(ValueError, match="covers"):
        rof.select_times(q, dt.datetime(1999, 12, 1), dt.datetime(2000, 1, 20))


def test_setup_runoff_writes_calving_on_the_grid(tmp_path):
    lon, lat, area, ocean = small_grid()
    dims = ("ny", "nx")
    expt = SimpleNamespace(
        hgrid=None,
        bathymetry=None,
        m6f_hgrid=SimpleNamespace(
            tlon=xr.DataArray(lon, dims=dims),
            tlat=xr.DataArray(lat, dims=dims),
            tarea=xr.DataArray(area, dims=dims),
        ),
        m6f_bathymetry=SimpleNamespace(
            tmask=xr.DataArray(ocean.astype(int), dims=dims)
        ),
        date_range=[dt.datetime(2000, 1, 10), dt.datetime(2000, 1, 20)],
        mom_input_dir=tmp_path,
    )
    times = pd.date_range("2000-01-01", periods=5, freq="7D")
    q = point_discharge([0.95], [61.0], np.arange(1, 6)[:, None] * 1e6, times)

    path = experiment.setup_runoff(expt, q, field="calving")

    out = xr.open_dataset(path)
    assert path.name == "calving.nc"
    assert (tmp_path / "calving_routing.nc").exists()
    assert out.calving.attrs["units"] == "kg m-2 s-1"
    ## 2000-01-08, -15 and -22 cover 10 to 20 January
    assert list(out.time.values) == list(times[1:4].values)
    np.testing.assert_allclose(
        (out.calving * area).sum(dims).values, [2e6, 3e6, 4e6], rtol=1e-6
    )
    with pytest.raises(ValueError, match="field"):
        experiment.setup_runoff(expt, q, field="icebergs")


def test_routing_records_where_points_go_and_plots(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    lon, lat, area, ocean = small_grid()
    times = pd.date_range("2000-01-01", periods=1)
    q = point_discharge([0.92, 6.0], [61.03, 61.0], [[1e6, 2e6]], times)

    flux, routing = rof.route_discharge(q, lon, lat, area, ocean)

    assert list(routing.status.values) == [0, 1]
    np.testing.assert_allclose(
        [routing.landing_lon[0], routing.landing_lat[0]], [1.05, 61.05]
    )
    assert 7 < float(routing.moved[0]) < 12
    np.testing.assert_allclose(routing.discharge, [1e6, 2e6])
    routing.to_netcdf(tmp_path / "routing.nc")
    ax = rof.plot_routing(
        xr.open_dataset(tmp_path / "routing.nc"), lon, lat, ocean, extent=(0, 3, 60, 62)
    )
    ax.figure.savefig(tmp_path / "routing.png")
    assert (tmp_path / "routing.png").stat().st_size > 0


def test_plot_routing_across_the_dateline(tmp_path):
    """Points on both sides of 180 degrees: the map is centred near 180, not 0, and no line
    goes around the globe."""
    pytest.importorskip("matplotlib")
    lon, lat = np.meshgrid(np.arange(178.05, 182.0, 0.1), np.arange(65.05, 67.0, 0.1))
    lon = (lon + 180) % 360 - 180  # -180..180, as many grids store it
    area = (6371e3 * np.deg2rad(0.1)) ** 2 * np.cos(np.deg2rad(lat))
    ocean = lat < 66.0
    times = pd.date_range("2000-01-01", periods=1)
    q = point_discharge([179.5, -179.5], [66.5, 66.5], [[1e6, 2e6]], times)
    _, routing = rof.route_discharge(q, lon, lat, area, ocean)
    assert (routing.status.values == 0).all()

    ax = rof.plot_routing(routing, lon, lat, ocean)
    ax.figure.savefig(tmp_path / "routing.png")

    width = np.diff(ax.get_xlim())[0]
    if hasattr(ax, "projection"):  # cartopy: metres; the points are 45 km apart
        assert width < 200e3
    else:  # degrees of longitude
        assert width < 5
    ## The grid's outline is drawn, closed, in map coordinates
    outline = [l for l in ax.lines if l.get_label() == "edge of the grid"]
    assert len(outline) == 1
    x, y = outline[0].get_data()
    assert (x[0], y[0]) == (x[-1], y[-1])
    for segment in ax.collections[-2].get_segments():
        assert np.abs(np.diff(segment[:, 0])) < width


def test_glofas_river_mouths_takes_only_pits():
    lat = np.array([61.0, 60.95, 60.9])
    lon = np.array([0.0, 0.05, 0.1, 0.15])
    ## River flowing east along the middle row and ending in a pit at 0.1 E; a pit at
    ## 0.15 E in the top row without water (inland sink); the ldd covers more than the data
    ldd = xr.DataArray(
        [[6, 6, 6, 5], [6, 6, 5, 4], [8, 8, 8, 8], [1, 1, 1, 1]],
        dims=("lat", "lon"),
        coords={"lat": [61.0, 60.95, 60.9, 60.85], "lon": lon},
    )
    times = pd.date_range("2000-01-01", periods=3)
    dis = np.zeros((3, 3, 4), dtype="float32")
    dis[:, 1, :3] = np.array([1.0, 2.0, 3.0]) * np.array([[1], [2], [3]])  # m3/s
    discharge = xr.DataArray(
        dis,
        dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": lat, "longitude": lon},
    )

    q = rof.glofas_river_mouths(discharge, ldd, chunk=2)

    assert q.sizes["point"] == 1
    assert (float(q.lon[0]), float(q.lat[0])) == (0.1, 60.95)
    np.testing.assert_allclose(q.isel(point=0), [3000.0, 6000.0, 9000.0])
    assert q.attrs["units"] == "kg s-1"
