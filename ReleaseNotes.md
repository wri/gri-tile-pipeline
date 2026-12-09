# Release notes for gri-tile-pipeline

## 2026/12/03
Clarified handling of year parameter in run-project as:
1. Typed `_invoke_tm_patch`'s `year` as `int | None`, matching existing behaviour: `run-project --tm-patch` without `--year` sends each polygon's `pred_year` (plantstart year - 1) as the TerraMatch yearOfAnalysis.
2. `run-project` now rejects `--year` combined with `--input` (request CSV) with a usage error. Previously `--year` was silently ignored, because request-CSV input always uses plantstart_year - 1.
3. Clarified `run-project` help text for `--year` and `--tm-patch`.
4. Clarified `tm-patch` help text for `--year` and `--year-column`: a populated `--year-column` value takes precedence, and `--year` is only the fallback for empty rows.

## 2026/10/08
1. Restructured test to comply with the unit and integration folder structure as appropriate.
2. Updated Github workflow to run smoke tests and unit tests

## 2026/09/16
1. Added control to pyproject.toml file for whether tests of golden or ARD tile datasets are run.
2. Updated conftest with the logic for handling this control.
3. Modified download_golden to include additional sample files used by tests
4. Updated setup_uv_all.sh script to run download_golden script following deployment.
5. Updated GitHub workflow file to exclude tests that use ARD tiles.

## 2026/06/29
1. Converted indicator-windows to use TreeCoverProjectPhaseYearRange enum definitions in gri-shared-library.
2. Modified missing.py to identify missing TTC over the inclusive ranges in TreeCoverProjectPhaseYearRange enum.
3. Optimized performance of missing.py as single-pass DuckDb queries.