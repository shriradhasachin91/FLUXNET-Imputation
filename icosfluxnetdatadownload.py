# ============================================================
# FLUXNET MULTI-FORMAT DATA LOADER
# ============================================================
# Supports:
# - CSV
# - NetCDF (.nc)
#
# Prepares:
# - carbon fluxes
# - meteorological variables
# - climate datasets
#
# for:
# - Transformers
# - VAEs
# - Denoising Autoencoders
# - GANs
# - Climate AI
# ============================================================

import os
import pandas as pd
import numpy as np
import xarray as xr

# ============================================================
# DATA DIRECTORY
# ============================================================

DATA_DIR = r"C:\Users\sachin budakoti\Downloads\network2\SCANDIVIAN_DATA"

# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = r"C:\Users\sachin budakoti\Downloads\network2\SCANDIVIAN_DATA\FLUXNET_PROCESSED"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# VARIABLES OF INTEREST
# ============================================================

TARGET_VARIABLES = [

    # --------------------------------------------------------
    # Carbon Fluxes
    # --------------------------------------------------------

    "NEE_VUT_REF",
    "GPP_NT_VUT_REF",
    "RECO_NT_VUT_REF",

    # --------------------------------------------------------
    # Energy Fluxes
    # --------------------------------------------------------

    "LE_F_MDS",
    "H_F_MDS",

    # --------------------------------------------------------
    # Meteorology
    # --------------------------------------------------------

    "TA_F",
    "RH",
    "VPD_F",
    "SW_IN_F",
    "LW_IN_F",
    "P_F",
    "WS_F",

    # --------------------------------------------------------
    # Soil
    # --------------------------------------------------------

    "SWC_F_MDS_1"
]

# ============================================================
# FIND FILES
# ============================================================

all_files = []

for file in os.listdir(DATA_DIR):

    if file.endswith(".csv") or file.endswith(".nc"):

        all_files.append(
            os.path.join(DATA_DIR, file)
        )

print(f"\nFound {len(all_files)} files")

# ============================================================
# LOAD DATASET
# ============================================================

all_dataframes = []

for filepath in all_files:

    filename = os.path.basename(filepath)

    print("\n================================================")
    print(f"Processing: {filename}")
    print("================================================")

    try:

        # ----------------------------------------------------
        # CSV FILES
        # ----------------------------------------------------

        if filepath.endswith(".csv"):

            df = pd.read_csv(filepath)

        # ----------------------------------------------------
        # NETCDF FILES
        # ----------------------------------------------------

        elif filepath.endswith(".nc"):

            ds = xr.open_dataset(filepath)

            df = ds.to_dataframe().reset_index()

        # ----------------------------------------------------
        # TIMESTAMP HANDLING
        # ----------------------------------------------------

        timestamp_columns = [

            "TIMESTAMP",
            "TIMESTAMP_START",
            "time"
        ]

        for col in timestamp_columns:

            if col in df.columns:

                df["TIMESTAMP"] = pd.to_datetime(
                    df[col],
                    errors="coerce"
                )

                break

        # ----------------------------------------------------
        # SELECT AVAILABLE VARIABLES
        # ----------------------------------------------------

        available_vars = [

            var for var in TARGET_VARIABLES

            if var in df.columns
        ]

        selected_columns = ["TIMESTAMP"] + available_vars

        selected_columns = list(
            dict.fromkeys(selected_columns)
        )

        df = df[selected_columns]

        # ----------------------------------------------------
        # ADD SITE NAME
        # ----------------------------------------------------

        site_name = filename.split("_")[1]

        df["SITE"] = site_name

        # ----------------------------------------------------
        # REPLACE MISSING FLAGS
        # ----------------------------------------------------

        df.replace(-9999, np.nan, inplace=True)

        # ----------------------------------------------------
        # APPEND
        # ----------------------------------------------------

        all_dataframes.append(df)

        print(df.head())

        print("\nShape:", df.shape)

    except Exception as e:

        print(f"\nFailed processing {filename}")

        print(e)

# ============================================================
# MERGE ALL DATASETS
# ============================================================

merged_df = pd.concat(
    all_dataframes,
    ignore_index=True
)

print("\n================================================")
print("FINAL MERGED DATASET")
print("================================================")

print(merged_df.shape)

# ============================================================
# SAVE MERGED DATASET
# ============================================================

merged_csv = os.path.join(
    OUTPUT_DIR,
    "FLUXNET_MERGED.csv"
)

merged_df.to_csv(
    merged_csv,
    index=False
)

print(f"\nSaved:\n{merged_csv}")

# ============================================================
# MISSING VALUE REPORT
# ============================================================

missing_report = pd.DataFrame({

    "Missing_Count":
    merged_df.isnull().sum(),

    "Missing_Percent":
    100 * merged_df.isnull().sum()
    / len(merged_df)

})

missing_report = missing_report.sort_values(
    by="Missing_Percent",
    ascending=False
)

print("\n================================================")
print("MISSING VALUE REPORT")
print("================================================")

print(missing_report)

# ============================================================
# SAVE REPORT
# ============================================================

report_csv = os.path.join(
    OUTPUT_DIR,
    "missing_value_report.csv"
)

missing_report.to_csv(report_csv)

print(f"\nSaved:\n{report_csv}")

print("\n================================================")
print("PROCESS COMPLETED SUCCESSFULLY")
print("================================================")