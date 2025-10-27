import os
import pandas as pd

# ===== CONFIG =====
INPUT_FILES = [
    rf"C:\Users\giuli\Documents\RA\Bentley Projects\Updated Cost Management\HPC Cost Dash\Past Reports\FY 2025\June\final_biwkly_with_assignment FY 25.csv",
    rf"C:\Users\giuli\Documents\RA\Bentley Projects\Updated Cost Management\HPC Cost Dash\final_biwkly_with_assignment.csv"
]

OUTPUT_FILE = r"C:\Users\giuli\Documents\RA\Bentley Projects\Updated Cost Management\HPC Cost Dash\YtoY.csv"
# ==================

def add_month_year_fields(df: pd.DataFrame) -> pd.DataFrame:
    df["MonthYearSort"] = pd.to_numeric(df["MonthYearSort"], errors="coerce").astype("Int64")
    y = (df["MonthYearSort"] // 100).astype(int)
    m = (df["MonthYearSort"] % 100).astype(int)

    month_map = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                 7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
    df["MonthYear"] = m.map(month_map) + " " + y.astype(str)

    # Fiscal year starts in July
    fy_year = y.where(m < 7, y + 1)
    df["FiscalYear"] = "FY" + fy_year.astype(str).str[-2:]

    # >>> add these <<<
    df["MonthNum"] = m
    df["FiscalMonthOrder"] = df["MonthNum"].where(df["MonthNum"] >= 7, df["MonthNum"] + 12) - 6
    df["MonthName"] = pd.to_datetime(df["MonthNum"], format="%m").dt.strftime("%B")

    return df

def main():
    frames = []
    for f in INPUT_FILES:
        if not os.path.exists(f):
            print(f"WARNING: Missing file -> {f}")
            continue
        df = pd.read_csv(f)
        df["SourceFile"] = os.path.basename(f)
        df = add_month_year_fields(df)
        frames.append(df)

    if not frames:
        raise SystemExit("No files loaded.")

    detailed = pd.concat(frames, ignore_index=True, sort=False)
    detailed = detailed.sort_values(["MonthYearSort", "SourceFile"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    detailed.to_csv(OUTPUT_FILE, index=False)
    print(f"Wrote: {OUTPUT_FILE} ({len(detailed):,} rows, {len(detailed.columns)} cols)")

if __name__ == "__main__":
    main()