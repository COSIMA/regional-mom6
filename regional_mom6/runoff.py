"""Put river runoff and land-ice discharge given at points (river mouths, glacier flux gates) onto
the ocean cells of a MOM6 grid, conserving mass."""

import warnings
from pathlib import Path

import dask.array as da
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
) -> tuple[coo_matrix, xr.Dataset]:
    """Return the sparse matrix that turns discharge at points (kg/s) into a flux on the grid
    (kg/m2/s), and where each point goes.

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
        A matrix of shape (ny * nx, number of points), and a dataset with, for each point, its
        position, the position of the ocean cell it lands on, the distance moved, and whether
        it was put on the grid (``status`` 0), dropped as outside the grid (1), or dropped as
        farther than ``max_distance_km`` from the ocean (2). See ``plot_routing``.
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

    matrix = coo_matrix(
        (weights, (rows, cols)), shape=(np.asarray(lon).size, point_lon.size)
    )
    landing_cell = wet[landing]
    status = np.where(inside, np.where(keep, 0, 2), 1).astype("int8")
    routing = xr.Dataset(
        {
            "lon": ("point", point_lon, {"units": "degrees_east"}),
            "lat": ("point", point_lat, {"units": "degrees_north"}),
            "landing_lon": (
                "point",
                np.asarray(lon, dtype=float).ravel()[landing_cell],
                {"units": "degrees_east"},
            ),
            "landing_lat": (
                "point",
                np.asarray(lat, dtype=float).ravel()[landing_cell],
                {"units": "degrees_north"},
            ),
            "moved": ("point", moved_km, {"units": "km"}),
            "status": (
                "point",
                status,
                {
                    "flag_values": np.array([0, 1, 2], dtype="int8"),
                    "flag_meanings": "on_grid outside_grid farther_than_max_distance",
                },
            ),
            "name": ("point", np.asarray(names).astype(str)),
        },
        attrs={
            "max_distance_km": "none" if max_distance_km is None else max_distance_km,
            "spread_radius_km": (
                "none" if spread_radius_km is None else spread_radius_km
            ),
            "max_cells": "none" if max_cells is None else max_cells,
        },
    )
    return matrix, routing


def route_discharge(
    discharge: xr.DataArray,
    lon: np.ndarray,
    lat: np.ndarray,
    area: np.ndarray,
    ocean_mask: np.ndarray,
    **kwargs,
) -> tuple[xr.DataArray, xr.Dataset]:
    """Return discharge at points as a flux on the grid (kg/m2/s), conserving mass, and where
    each point goes (see ``routing_matrix``; with the mean discharge of each point added).

    Arguments:
        discharge: Discharge (kg/s) with dimensions (time, point) and coordinates ``lon`` and
            ``lat`` along ``point``.
        lon, lat, area, ocean_mask: The grid, see ``routing_matrix``.
        **kwargs: Passed to ``routing_matrix``.

    Returns:
        The flux with dimensions (time, ny, nx), as a lazy (dask) array computed one record
        at a time, and the routing dataset.
    """
    matrix, routing = routing_matrix(
        discharge["lon"].values,
        discharge["lat"].values,
        lon,
        lat,
        area,
        ocean_mask,
        names=discharge["name"].values if "name" in discharge.coords else None,
        **kwargs,
    )
    matrix = matrix.tocsr()
    ny, nx = np.shape(lon)
    q = np.nan_to_num(discharge.transpose("time", "point").values)

    def to_grid(block):
        return (matrix @ block.T).T.reshape(-1, ny, nx).astype("float32")

    ## Lazy: one record of (ny, nx) is computed at a time when written
    flux = da.from_array(q, chunks=(1, q.shape[1])).map_blocks(
        to_grid,
        chunks=((1,) * q.shape[0], (ny,), (nx,)),
        new_axis=2,
        dtype="float32",
    )
    routing["discharge"] = (
        "point",
        np.nanmean(q, axis=0),
        {"units": "kg s-1", "long_name": "mean discharge"},
    )
    flux = xr.DataArray(
        flux,
        dims=("time", "ny", "nx"),
        coords={"time": discharge["time"].values},
        attrs={"units": "kg m-2 s-1"},
    )
    return flux, routing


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


def glofas_river_mouths(
    discharge: xr.DataArray, ldd: xr.DataArray, chunk: int = 31
) -> xr.DataArray:
    """Return GloFAS river discharge at the river mouths (kg/s).

    GloFAS discharge is accumulated along each river, so only the mouths may be used, or a
    river is counted many times. The mouths are the pits of the GloFAS local drainage
    direction map (``ldd == 5``); every catchment ends in exactly one, so all of them are
    kept, including small ones (most of Greenland's runoff leaves through small mouths).
    Pits without discharge in the period (inland sinks, outside the discharge file) are left out.

    Arguments:
        discharge: GloFAS daily discharge (m3/s), e.g. ``dis24``, with dimensions (time,
            latitude, longitude). Read ``chunk`` records at a time, so it can be a lazily
            opened file of many years.
        ldd: The GloFAS local drainage direction map of the same version
            (``ldd_glofas_v4_0.nc``), with coordinates ``lat`` and ``lon`` or ``latitude`` and
            ``longitude``; it may cover more than ``discharge``.
        chunk: Number of records read at a time.

    Returns:
        Discharge in kg/s (density 1000 kg/m3) with dimensions (time, point) and coordinates
        ``lon`` and ``lat``, with the times of ``discharge``.
    """
    ldd = ldd.rename(
        {k: v for k, v in (("lat", "latitude"), ("lon", "longitude")) if k in ldd.dims}
    )
    ldd = ldd.sel(
        latitude=discharge["latitude"],
        longitude=discharge["longitude"],
        method="nearest",
        tolerance=1e-3,
    )
    j, i = np.nonzero(ldd.values == 5)
    values = np.empty((discharge.sizes["time"], j.size), dtype="float32")
    dims = ("time", "latitude", "longitude")
    for t0 in range(0, discharge.sizes["time"], chunk):
        block = discharge.isel(time=slice(t0, t0 + chunk)).transpose(*dims).values
        values[t0 : t0 + block.shape[0]] = block[:, j, i]
    has_water = np.nan_to_num(values).max(axis=0) > 0
    values = np.nan_to_num(values[:, has_water]) * 1000.0
    return xr.DataArray(
        values,
        dims=("time", "point"),
        coords={
            "time": discharge["time"].values,
            "lon": ("point", discharge["longitude"].values[i[has_water]].astype(float)),
            "lat": ("point", discharge["latitude"].values[j[has_water]].astype(float)),
        },
        attrs={
            "units": "kg s-1",
            "long_name": "river discharge at GloFAS river mouths",
        },
    )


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


def plot_routing(
    routing: xr.Dataset,
    lon: np.ndarray,
    lat: np.ndarray,
    ocean_mask: np.ndarray,
    extent: tuple[float, float, float, float] | None = None,
    ax=None,
):
    """Plot where each point goes: its position (circle, size by discharge), a line to the
    ocean cell it lands on (dot), and dropped points (crosses), over the coastline and the
    outline of the grid (so that points dropped outside the grid can be told apart).

    Everything is drawn in the map's own coordinates, so maps across the dateline or over a
    pole (for example all Arctic rivers) come out right.

    Arguments:
        routing: The dataset written by ``experiment.setup_runoff`` (``<field>_routing.nc``)
            or returned by ``route_discharge``.
        lon, lat, ocean_mask: The grid (2-D), as for ``route_discharge``.
        extent: (west, east, south, north) in degrees to zoom to; ``west`` may be larger
            than ``east`` for a box across the dateline. Default: all points that were
            placed (dropped points are shown only where they fall inside that view).
        ax: Axes to draw on; with cartopy installed a cartopy ``GeoAxes``. Default: a new
            figure, in a stereographic projection centred on the points if cartopy is
            installed, else in longitude and latitude.

    Returns:
        The axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    try:
        import cartopy.crs as ccrs
    except ImportError:
        ccrs = None

    plon = np.asarray(routing["lon"].values, dtype=float)
    plat = np.asarray(routing["lat"].values, dtype=float)
    on = routing["status"].values == 0
    if extent is not None:
        west, east, south, north = extent
        span = (east - west) % 360 or 360
        inside = ((plon - west) % 360 <= span) & (plat >= south) & (plat <= north)
    else:
        inside = on if on.any() else np.ones(plon.size, dtype=bool)
    if not inside.any():
        raise ValueError("No points inside the extent.")

    ## Centre of the points: their mean direction from the Earth's centre
    phi, lam = np.deg2rad(plat[inside]), np.deg2rad(plon[inside])
    xyz = np.array(
        [
            (np.cos(phi) * np.cos(lam)).mean(),
            (np.cos(phi) * np.sin(lam)).mean(),
            np.sin(phi).mean(),
        ]
    )
    lon0 = float(np.rad2deg(np.arctan2(xyz[1], xyz[0])))
    lat0 = float(np.rad2deg(np.arctan2(xyz[2], np.hypot(xyz[0], xyz[1]))))

    if ax is None:
        if ccrs is not None:
            projection = ccrs.Stereographic(
                central_longitude=lon0, central_latitude=lat0
            )
            ax = plt.figure(figsize=(8, 8)).add_subplot(projection=projection)
        else:
            ax = plt.figure(figsize=(8, 8)).add_subplot()

    if ccrs is not None and hasattr(ax, "projection"):
        source = ccrs.PlateCarree()

        def to_map(x, y):
            out = ax.projection.transform_points(
                source, np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            )
            return out[..., 0], out[..., 1]

    else:

        def to_map(x, y):  # longitudes within 180 degrees of the centre
            return (np.asarray(x, dtype=float) - lon0 + 180) % 360 - 180 + lon0, y

    px, py = to_map(plon, plat)
    lx, ly = to_map(routing["landing_lon"].values, routing["landing_lat"].values)

    ## Zoom to the points (and where they land), in map coordinates
    xs = np.concatenate([px[inside], lx[inside & on]])
    ys = np.concatenate([py[inside], ly[inside & on]])
    margin = 0.05 * max(np.ptp(xs), np.ptp(ys), 1e-9)
    box = (xs.min() - margin, xs.max() + margin, ys.min() - margin, ys.max() + margin)
    ax.set_xlim(box[:2])
    ax.set_ylim(box[2:])

    ## Coastline of the grid, from the cells inside the box
    gx, gy = to_map(lon, lat)
    near = (gx >= box[0]) & (gx <= box[1]) & (gy >= box[2]) & (gy <= box[3])
    rows, cols = np.flatnonzero(near.any(axis=1)), np.flatnonzero(near.any(axis=0))
    if rows.size and cols.size:
        block = np.s_[
            max(rows[0] - 1, 0) : rows[-1] + 2, max(cols[0] - 1, 0) : cols[-1] + 2
        ]
        ax.contour(
            gx[block],
            gy[block],
            (np.asarray(ocean_mask)[block] > 0).astype(float),
            levels=[0.5],
            colors="0.4",
            linewidths=0.6,
        )

    ## Outline of the grid: its outermost cell centres, all the way round
    lon2, lat2 = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    edge_lon = np.concatenate(
        [lon2[0, :], lon2[1:, -1], lon2[-1, -2::-1], lon2[-2::-1, 0]]
    )
    edge_lat = np.concatenate(
        [lat2[0, :], lat2[1:, -1], lat2[-1, -2::-1], lat2[-2::-1, 0]]
    )
    ex, ey = to_map(edge_lon, edge_lat)
    ax.plot(ex, ey, color="0.2", lw=1.0, ls="--", label="edge of the grid", zorder=2)

    sel = inside & on
    in_box = (px >= box[0]) & (px <= box[1]) & (py >= box[2]) & (py <= box[3])
    q = routing["discharge"].values if "discharge" in routing else np.ones(on.size)
    q = np.nan_to_num(np.asarray(q, dtype=float))
    size = 4 + 60 * np.sqrt(q / max(q[inside].max(), 1e-30))
    ax.scatter(
        px[sel],
        py[sel],
        s=size[sel],
        facecolors="none",
        edgecolors="tab:blue",
        linewidths=0.8,
        label="original position",
        zorder=3,
    )
    segments = np.stack([np.stack([px, py], -1), np.stack([lx, ly], -1)], axis=1)
    ax.add_collection(
        LineCollection(segments[sel], colors="tab:red", linewidths=0.7, zorder=4)
    )
    ax.scatter(
        lx[sel], ly[sel], s=6, color="tab:red", label="ocean cell it lands on", zorder=5
    )
    dropped = (inside | in_box) & ~on
    if dropped.any():
        ax.scatter(
            px[dropped],
            py[dropped],
            s=20,
            marker="x",
            color="0.2",
            label="dropped",
            zorder=3,
        )
    ax.legend(loc="lower left", fontsize=8)
    return ax
