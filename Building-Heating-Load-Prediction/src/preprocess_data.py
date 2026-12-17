import json

import numpy as np
import pandas as pd


from config import DATA_PATH, FEATURES, GEOMETRY, OUTPUT_DIR, PROJECT_DIR

RAW_PATH = DATA_PATH
PROCESSED_PATH = PROJECT_DIR / "data" / "processed" / "energy_efficiency_clean.csv"
SUMMARY_PATH = OUTPUT_DIR / "data_cleaning_summary.json"
MODEL_COLUMNS = [*FEATURES, "Y1"]
GEOMETRY_COLUMNS = GEOMETRY
IQR_COLUMNS = [*GEOMETRY_COLUMNS, "X7", "Y1"]


def clean_data(raw):
    records = raw[MODEL_COLUMNS].dropna(how="all")
    missing = records.isna().any(axis=1)
    numeric = records.loc[~missing].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(numeric).all(axis=1)
    values = numeric.loc[finite]

    checks = pd.DataFrame(
        {
            "compactness_range": values["X1"].gt(0) & values["X1"].le(1),
            "positive_geometry": values[["X2", "X3", "X4", "X5"]].gt(0).all(axis=1),
            "building_area_identity": np.isclose(
                values["X2"], values["X3"] + 2 * values["X4"], rtol=0, atol=1e-6
            ),
            "orientation_code": values["X6"].isin([2, 3, 4, 5]),
            "glazing_area_range": values["X7"].between(0, 1),
            "glazing_distribution_code": values["X8"].isin(range(6)),
            "glazing_distribution_consistency": values["X7"].eq(0)
            == values["X8"].eq(0),
            "nonnegative_heating_load": values["Y1"].ge(0),
        },
        index=values.index,
    )
    clean = values.loc[checks.all(axis=1)].copy()
    if clean.empty:
        raise ValueError("No usable records remain after cleaning.")
    clean[["X6", "X8"]] = clean[["X6", "X8"]].astype(int)

    # IQR is a diagnostic across building shapes. A flag alone does not make
    # a valid simulation record an error.
    screened = clean[IQR_COLUMNS]
    q1 = screened.quantile(0.25)
    q3 = screened.quantile(0.75)
    width = 1.5 * (q3 - q1)
    lower = q1 - width
    upper = q3 + width
    flagged = screened.lt(lower) | screened.gt(upper)
    iqr_by_column = pd.DataFrame(
        {"lower": lower, "upper": upper, "flagged": flagged.sum().astype(int)}
    )
    shape_counts = clean.groupby(GEOMETRY_COLUMNS).size()
    summary = {
        "input_rows": len(records),
        "removed_rows": len(records) - len(clean),
        "removed_missing": int(missing.sum()),
        "removed_nonnumeric_or_nonfinite": int((~finite).sum()),
        "removed_invalid": int((~checks.all(axis=1)).sum()),
        "failed_checks": (~checks).sum().to_dict(),
        "retained_rows": len(clean),
        "retained_exact_duplicate_rows": int(clean.duplicated().sum()),
        "building_shapes": len(shape_counts),
        "min_rows_per_shape": int(shape_counts.min()),
        "max_rows_per_shape": int(shape_counts.max()),
        "iqr_flagged_rows_for_review": int(flagged.any(axis=1).sum()),
        "iqr_by_column": iqr_by_column.round(8).to_dict(orient="index"),
    }
    return clean, summary


if __name__ == "__main__":
    raw = pd.read_excel(RAW_PATH, usecols=MODEL_COLUMNS)
    clean, summary = clean_data(raw)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_PATH, index=False)
    SUMMARY_PATH.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Retained {summary['retained_rows']} of {summary['input_rows']} records")
    print(f"Saved {PROCESSED_PATH}")
    print(f"Saved {SUMMARY_PATH}")
