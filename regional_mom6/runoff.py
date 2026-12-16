"""Put river runoff and land-ice discharge given at points (river mouths, glacier flux gates) onto
the ocean cells of a MOM6 grid, conserving mass."""

import warnings
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0
SECONDS_PER_YEAR = 365.25 * 86400.0


def _unit_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Return points on the unit sphere for longitudes and latitudes in degrees."""
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def _km(chord: np.ndarray) -> np.ndarray:
    """Return the great-circle distance in km of a chord on the unit sphere."""
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.asarray(chord) / 2, 0, 1))


def _chord(distance_km: float) -> float:
    """Return the chord on the unit sphere of a great-circle distance in km."""
    return 2 * np.sin(min(distance_km / EARTH_RADIUS_KM, np.pi) / 2)


def routing_matrix(
    point_lon: np.ndarray,
    point_lat: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    area: np.ndarray,
    ocean_mask: np.ndarray,
    max_distance_km: float | None = None,
    spread_radius_km: float | None = None,
    max_cells: int | None = None,
    names: np.ndarray | None = None,
) -> coo_matrix:
    """Return the sparse matrix that turns discharge at points (kg/s) into a flux on the grid (kg/m2/s).

    Points outside the grid are dropped: a point is inside if it lies within one cell size
    (the square root of the cell area) of the nearest cell centre, land or ocean. Every other
    point lands on the nearest ocean cell, however far inland it is (a river mouth or glacier
    in a fjord the grid does not resolve), unless ``max_distance_km`` is given. With
    ``spread_radius_km`` the discharge is divided equally among the ocean cells within that
    distance of the landing cell, nearest first and at most ``max_cells`` of them. The points
    dropped and the points moved farthest are printed.

    Arguments:
        point_lon, point_lat: Positions of the points (degrees), 1-D.
        lon, lat: Positions of the cell centres of the grid (degrees), 2-D (ny, nx).
        area: Cell areas (m2), 2-D.
        ocean_mask: True (or 1) for ocean cells, 2-D.
        max_distance_km: Drop points farther than this from the ocean cell they would land
            on. None (default): no limit.
        spread_radius_km: Radius over which a point's discharge is spread. None: one cell.
        max_cells: Largest number of cells a point is spread over. None: no limit.
        names: Names of the points, for the printed summary.

    Returns:
        A matrix of shape (ny * nx, number of points).
    """
    point_lon = np.asarray(point_lon, dtype=float).ravel()
    point_lat = np.asarray(point_lat, dtype=float).ravel()
    names = np.arange(point_lon.size) if names is None else np.asarray(names)
    area = np.asarray(area, dtype=float).ravel()
    all_xyz = _unit_xyz(
        np.asarray(lon, dtype=float).ravel(), np.asarray(lat, dtype=float).ravel()
    )
    wet = np.flatnonzero(np.asarray(ocean_mask).ravel() > 0)
    if wet.size == 0:
        raise ValueError("The grid has no ocean cells.")
    point_xyz = _unit_xyz(point_lon, point_lat)

    ## Inside the grid: within one cell size of the nearest cell centre
    chord_any, nearest_any = cKDTree(all_xyz).query(point_xyz)
    cell_size_km = np.sqrt(area[nearest_any]) / 1e3
    inside = _km(chord_any) <= cell_size_km

    tree = cKDTree(all_xyz[wet])
    chord, landing = tree.query(point_xyz)
    moved_km = _km(chord)
    keep = inside.copy()
    if max_distance_km is not None:
        keep &= moved_km <= max_distance_km

    print(
        f"{keep.sum()} of {keep.size} points put on the grid; "
        f"{(~inside).sum()} outside the grid dropped"
        + (
            f", {(inside & ~keep).sum()} farther than {max_distance_km} km from the ocean dropped"
            if max_distance_km is not None
            else ""
        )
    )
    farthest = [p for p in np.argsort(-moved_km) if keep[p]][:5]
    if farthest:
        print(
            "  moved farthest to the ocean: "
            + ", ".join(f"{names[p]} {moved_km[p]:.0f} km" for p in farthest)
        )

    rows, cols, weights = [], [], []
    for p in np.flatnonzero(keep):
        targets = np.array([landing[p]])
        if spread_radius_km is not None:
            near = np.array(
                tree.query_ball_point(tree.data[landing[p]], _chord(spread_radius_km))
            )
            order = np.argsort(
                np.linalg.norm(tree.data[near] - tree.data[landing[p]], axis=1),
                kind="stable",
            )
            targets = near[order][:max_cells]
        cells = wet[targets]
        rows.extend(cells)
        cols.extend([p] * cells.size)
        weights.extend(1.0 / (cells.size * area[cells]))

    return coo_matrix(
        (weights, (rows, cols)), shape=(np.asarray(lon).size, point_lon.size)
    )


def route_discharge(
    discharge: xr.DataArray,
    lon: np.ndarray,
    lat: np.ndarray,
    area: np.ndarray,
    ocean_mask: np.ndarray,
    **kwargs,
) -> xr.DataArray:
    """Return discharge at points as a flux on the grid (kg/m2/s), conserving mass.

    Arguments:
        discharge: Discharge (kg/s) with dimensions (time, point) and coordinates ``lon`` and
            ``lat`` along ``point``.
        lon, lat, area, ocean_mask: The grid, see ``routing_matrix``.
        **kwargs: Passed to ``routing_matrix``.

    Returns:
        The flux with dimensions (time, ny, nx).
    """
    matrix = routing_matrix(
        discharge["lon"].values,
        discharge["lat"].values,
        lon,
        lat,
        area,
        ocean_mask,
        names=discharge["name"].values if "name" in discharge.coords else None,
        **kwargs,
    ).tocsr()
    ny, nx = np.shape(lon)
    q = np.nan_to_num(discharge.transpose("time", "point").values)
    flux = (matrix @ q.T).T.reshape(-1, ny, nx)
    return xr.DataArray(
        flux,
        dims=("time", "ny", "nx"),
        coords={"time": discharge["time"].values},
        attrs={"units": "kg m-2 s-1"},
    )


def geus_solid_discharge(path: str | Path) -> xr.DataArray:
    """Return the Greenland solid ice discharge per flux gate (kg/s) from GEUS ``gate.nc``.

    The file is ``gate.nc`` of doi:10.22008/promice/data/ice_discharge/d/v02 (Mankoff et al.,
    2020), with the discharge of each gate in Gt/yr and its position in ``mean_lon`` and
    ``mean_lat``. The gates lie a few km upstream of the glacier fronts.
    """
    ds = xr.open_dataset(path)
    if ds["discharge"].attrs.get("units") != "Gt yr-1":
        raise ValueError(
            f"{path}: discharge in {ds['discharge'].attrs.get('units')}, expected Gt yr-1"
        )
    discharge = ds["discharge"].transpose("time", "gate") * 1e12 / SECONDS_PER_YEAR
    discharge = discharge.rename(gate="point").assign_coords(
        lon=("point", ds["mean_lon"].values.astype(float)),
        lat=("point", ds["mean_lat"].values.astype(float)),
    )
    if "name_Mouginot" in ds:
        discharge = discharge.assign_coords(
            name=("point", ds["name_Mouginot"].values.astype(str))
        )
    discharge.attrs = {
        "units": "kg s-1",
        "long_name": "solid ice discharge per flux gate",
        "source": "GEUS, doi:10.22008/promice/data/ice_discharge/d/v02",
    }
    return discharge


def select_times(discharge: xr.DataArray, start, end) -> xr.DataArray:
    """Return the records from ``start`` to ``end`` plus one record either side, so that
    the whole period lies between records."""
    times = discharge["time"].values
    first = max(np.searchsorted(times, np.datetime64(start), side="right") - 1, 0)
    last = min(np.searchsorted(times, np.datetime64(end), side="left"), times.size - 1)
    if times[first] > np.datetime64(start) or times[last] < np.datetime64(end):
        raise ValueError(
            f"The discharge covers {times[0]} to {times[-1]}, not {start} to {end}."
        )
    return discharge.isel(time=slice(first, last + 1))


def write_flux(
    flux: xr.DataArray,
    lon: np.ndarray,
    lat: np.ndarray,
    path: str | Path,
    name: str,
    long_name: str,
) -> None:
    """Write a flux (time, ny, nx) for FMS's data_override, one record at a time."""
    ny, nx = np.shape(lon)
    with netCDF4.Dataset(path, "w") as nc:
        nc.createDimension("time", None)
        nc.createDimension("ny", ny)
        nc.createDimension("nx", nx)
        t = nc.createVariable("time", "f8", ("time",))
        t.units, t.calendar, t.cartesian_axis = (
            "days since 1900-01-01 00:00:00",
            "gregorian",
            "T",
        )
        for dim in ("ny", "nx"):
            v = nc.createVariable(dim, "f8", (dim,))
            v[:] = np.arange(nc.dimensions[dim].size)
        for var, values, units in (
            ("lon", lon, "degrees_east"),
            ("lat", lat, "degrees_north"),
        ):
            v = nc.createVariable(var, "f8", ("ny", "nx"))
            v.units = units
            v[:] = values
        v = nc.createVariable(
            name, "f4", ("time", "ny", "nx"), zlib=True, chunksizes=(1, ny, nx)
        )
        v.units, v.long_name = "kg m-2 s-1", long_name
        days = (flux["time"].values - np.datetime64("1900-01-01")) / np.timedelta64(
            1, "D"
        )
        for n in range(flux.sizes["time"]):
            t[n] = days[n]
            v[n] = flux.isel(time=n).values
