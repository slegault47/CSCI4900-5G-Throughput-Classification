import pandas as pd

CSV_PATH = "Lumos5G-v1.0.csv"

def main():
    df = pd.read_csv(CSV_PATH)

    print("=== DATASET SHAPE ===")
    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]}")

    print("\n=== COLUMNS & DATA TYPES ===")
    for col, dtype in df.dtypes.items():
        print(f"  - {col}: {dtype}")

    print("\n=== FIRST 3 ROWS ===")
    print(df.head(3).to_string())

    print("\n=== MISSING VALUES ===")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("  None")
    else:
        print(missing.to_string())

    # Check common run ID and throughput column names
    for candidate in ["run_num", "run_id", "trace_id"]:
        if candidate in df.columns:
            print(f"\n=== UNIQUE RUNS ({candidate}) ===")
            print(f"  Total runs: {df[candidate].nunique()}")
            print("  Sample run sizes (first 5):")
            print(df[candidate].value_counts().head(5).to_string())
            break

    for candidate in ["Throughput", "throughput", "DL_Throughput"]:
        if candidate in df.columns:
            print(f"\n=== THROUGHPUT SUMMARY ({candidate}) ===")
            print(df[candidate].describe().to_string())
            q33, q67 = df[candidate].quantile([0.33, 0.67]).values
            print(f"  33rd percentile: {q33:.2f} | 67th percentile: {q67:.2f}")
            break

if __name__ == "__main__":
    main()
