import csv
from pathlib import Path

import pytest

PREMADE = Path(__file__).parents[1] / "demos" / "premade_run_directories"

## Files and variables written by experiment.setup_era5
ERA5_FILES = {
    "./INPUT/2t_ERA5.nc": "t2m",
    "./INPUT/10u_ERA5.nc": "u10",
    "./INPUT/10v_ERA5.nc": "v10",
    "./INPUT/sp_ERA5.nc": "sp",
    "./INPUT/q_ERA5.nc": "q",
    "./INPUT/msdwswrf_ERA5.nc": "msdwswrf",
    "./INPUT/msdwlwrf_ERA5.nc": "msdwlwrf",
    "./INPUT/trr_ERA5.nc": "trr",
    "./INPUT/tsfr_ERA5.nc": "tsfr",
}
SHORTWAVE = [
    "sw_flux_vis_dir_dn",
    "sw_flux_vis_dif_dn",
    "sw_flux_nir_dir_dn",
    "sw_flux_nir_dif_dn",
]


def read_data_table(name):
    """Return {field: (variable, file, factor)} of a premade data_table."""
    rows = {}
    with open(PREMADE / name / "data_table") as f:
        for row in csv.reader(f, skipinitialspace=True):
            if row:
                rows[row[1]] = (row[2], row[3], float(row[5]))
    return rows


def test_era5_data_table_reads_what_setup_era5_writes():
    table = read_data_table("era5_surface")
    for field, (variable, file, _) in table.items():
        if file:
            assert ERA5_FILES.get(file) == variable, field


def test_era5_data_table_fills_the_fields_jra_does():
    era5 = read_data_table("era5_surface")
    jra = read_data_table("jra_surface")
    missing = [f for f, (_, file, _) in jra.items() if file and not era5[f][1]]
    assert missing == []


def test_era5_data_table_radiation():
    table = read_data_table("era5_surface")
    assert table["lw_flux_dn"][:2] == ("msdwlwrf", "./INPUT/msdwlwrf_ERA5.nc")
    assert {table[f][0] for f in SHORTWAVE} == {"msdwswrf"}
    assert sum(table[f][2] for f in SHORTWAVE) == pytest.approx(1.0)
