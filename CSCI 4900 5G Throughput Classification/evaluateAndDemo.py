"""
Requirements:
    pip install pandas numpy scikit-learn matplotlib pillow
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    recall_score,
)

# Step 1. Configure 
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "Lumos5G-v1.0.csv"
OUT_DIR = BASE_DIR / "project11_outputs"
OUT_DIR.mkdir(exist_ok=True)

RUN_COL = "run_num"
TARGET_COL = "Throughput"
CAT_COLS = ["nrStatus", "mobility_mode", "trajectory_direction"]
N_LAGS = 5
USE_PAPER_CUTOFFS = False  # False = training-set quantiles (33%/67%); True = 300/700 Mbps
MAKE_GIF = True # Set False to skip animated GIF generation

CLASS_NAMES = ["Low", "Med", "High"]


def to_band(series, low_cut, high_cut):
    return np.where(series < low_cut, 0, np.where(series <= high_cut, 1, 2))


def clean_sensor_quirks(df):
    df = df.copy()
    # Android reports INT_MAX (~2.147e9) when lte_rssnr is unavailable
    if "lte_rssnr" in df.columns:
        df.loc[df["lte_rssnr"].abs() > 1e6, "lte_rssnr"] = np.nan

    # Explicit binary flag: 1 when 5G NR signal metrics are present, 0 when on 4G/absent
    if "nr_ssRsrp" in df.columns:
        df["has_5g_signal"] = df["nr_ssRsrp"].notna().astype(int)
    return df


def build_features(sub_df, low_cut, high_cut):
    """Create lagged throughput features and next-step target strictly within each run."""
    out = []
    for _, grp in sub_df.groupby(RUN_COL, sort=False):
        g = grp.copy()
        g["curr_band"] = to_band(g[TARGET_COL], low_cut, high_cut)

        # Lagged throughput history (t-1 ... t-N)
        for lag in range(1, N_LAGS + 1):
            g[f"tput_lag_{lag}"] = g[TARGET_COL].shift(lag)

        # Rolling stats + recent trend (delta)
        g["tput_roll_mean"] = g[TARGET_COL].rolling(N_LAGS).mean()
        g["tput_roll_std"] = g[TARGET_COL].rolling(N_LAGS).std()
        g["tput_delta_1"] = g[TARGET_COL] - g["tput_lag_1"]

        # Target: throughput band at next timestep (t+1)
        g["next_band"] = g["curr_band"].shift(-1)
        out.append(g)

    combined = pd.concat(out, ignore_index=True)
    return combined.dropna(subset=["next_band", f"tput_lag_{N_LAGS}"]).reset_index(drop=True)


def prepare_matrices(train_feat, test_feat):
    """One-hot encode categoricals and median-impute numerics using training data only."""
    drop_cols = {RUN_COL, "next_band"}
    present_cats = [c for c in CAT_COLS if c in train_feat.columns]
    num_cols = [
        c for c in train_feat.select_dtypes(include=[np.number]).columns
        if c not in drop_cols
    ]

    # Drop any numeric column that is 100% NaN in the training set (e.g., lte_rssnr)
    num_cols = [c for c in num_cols if train_feat[c].notna().any()]

    # Fit numeric medians on training set only
    train_medians = train_feat[num_cols].median().fillna(0.0)
    X_train_num = train_feat[num_cols].fillna(train_medians)
    X_test_num = test_feat[num_cols].fillna(train_medians)

    # One-hot encode categoricals and align test columns to train columns
    if present_cats:
        X_train_cat = pd.get_dummies(
            train_feat[present_cats].fillna("UNKNOWN"),
            columns=present_cats,
            dtype=int,
        )
        X_test_cat = pd.get_dummies(
            test_feat[present_cats].fillna("UNKNOWN"),
            columns=present_cats,
            dtype=int,
        ).reindex(columns=X_train_cat.columns, fill_value=0)
        X_train = pd.concat([X_train_num, X_train_cat], axis=1)
        X_test = pd.concat([X_test_num, X_test_cat], axis=1)
    else:
        X_train, X_test = X_train_num, X_test_num

    y_train = train_feat["next_band"].astype(int).values
    y_test = test_feat["next_band"].astype(int).values
    return X_train, y_train, X_test, y_test


def evaluate_slice(name, y_true, y_base, y_model, model_name):
    """Print Macro-F1 and Low-class Recall on a specific test slice."""
    if len(y_true) == 0:
        print(f"  [{name}] No samples in test set.")
        return
    base_f1 = f1_score(y_true, y_base, average="macro", zero_division=0)
    mod_f1 = f1_score(y_true, y_model, average="macro", zero_division=0)
    base_low = recall_score(y_true, y_base, labels=[0], average="macro", zero_division=0)
    mod_low = recall_score(y_true, y_model, labels=[0], average="macro", zero_division=0)
    print(
        f"  {name:<24} (n={len(y_true):5,}) | "
        f"Baseline F1: {base_f1:.4f} (Low Rec: {base_low:.2f}) | "
        f"{model_name} F1: {mod_f1:.4f} (Low Rec: {mod_low:.2f})"
    )


def save_confusion_matrices(y_test, y_base, y_best, best_name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, preds, title in [
        (axes[0], y_base, "Persistence Baseline"),
        (axes[1], y_best, f"{best_name} (Upgraded)"),
    ]:
        cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
        disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(title)
    plt.suptitle("Held-Out Test Set Confusion Matrices", fontsize=13, y=1.02)
    plt.tight_layout()
    out_path = OUT_DIR / "confusion_matrices.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path.name}")


def save_feature_importance(clf, feature_names, model_name, top_k=15):
    if not hasattr(clf, "feature_importances_"):
        return
    imp = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=True)
    top = imp.tail(top_k)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    top.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Top {top_k} Features — {model_name}")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    out_path = OUT_DIR / "feature_importance.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path.name}")


def find_best_failure_window(test_feat, y_test, y_pred, preferred_run=95):
    """Find a dramatic High->Low drop where the model misses/lags, preferring Run 95."""
    runs = test_feat[RUN_COL].unique()
    if preferred_run in runs:
        run_id = preferred_run
    else:
        run_id = runs[0]

    mask = (test_feat[RUN_COL] == run_id).values
    run_slice = test_feat[mask].reset_index(drop=True)
    y_t = y_test[mask]
    y_p = y_pred[mask]

    # Look for a High (2) -> Low (0) or Med/High -> Low miss
    drops = np.where((y_t == 0) & (y_p == 2))[0]
    if len(drops) == 0:
        drops = np.where((y_t == 0) & (y_p != 0))[0]
    center = int(drops[-1]) if len(drops) > 0 else len(run_slice) // 2

    start = max(0, center - 15)
    end = min(len(run_slice), center + 15)
    return run_id, run_slice, y_t, y_p, start, end


def save_failure_zoom_and_replay(test_feat, y_test, y_pred, y_proba, q1, q2, model_name):
    run_id, run_slice, y_t, y_p, start, end = find_best_failure_window(test_feat, y_test, y_pred)
    conf = y_proba[(test_feat[RUN_COL] == run_id).values].max(axis=1)
    t_full = np.arange(len(run_slice))

    # Zoomed-in Failure Case Plot
    sl = slice(start, end)
    t_z = t_full[sl]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    ax1.plot(t_z, run_slice[TARGET_COL].values[sl], marker="o", markersize=4, label="Actual Throughput (Mbps)")
    ax1.axhline(q1, color="orange", linestyle="--", alpha=0.7, label=f"Low/Med ({q1:.0f} Mbps)")
    ax1.axhline(q2, color="green", linestyle="--", alpha=0.7, label=f"Med/High ({q2:.0f} Mbps)")
    ax1.set_ylabel("Throughput (Mbps)")
    ax1.set_title(f"Failure Case Zoom: Run {run_id} (t = {start}s to {end}s) — Sudden Drop Lag")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.3)

    ax2.step(t_z, y_t[sl], where="post", color="black", linewidth=2, label="True Next Band")
    ax2.step(t_z, y_p[sl], where="post", color="tab:red", linestyle="--", linewidth=1.8, label=f"Predicted ({model_name})")
    # Highlight misclassified timestamps
    misses = t_z[y_t[sl] != y_p[sl]]
    if len(misses) > 0:
        ax2.scatter(misses, y_p[sl][y_t[sl] != y_p[sl]], color="red", zorder=5, s=45, label="Misclassified")
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(CLASS_NAMES)
    ax2.set_xlabel("Time Step (seconds)")
    ax2.set_ylabel("Throughput Class")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    zoom_path = OUT_DIR / "failure_case_zoom.png"
    plt.savefig(zoom_path, dpi=150)
    plt.close()
    print(f"Saved: {zoom_path.name}")

    # Optional Animated Trace Replay GIF (for Video)
    if not MAKE_GIF:
        return
    try:
        # Animate a 60-second window around the failure case for a crisp ~12-second video clip
        a_start = max(0, start - 15)
        a_end = min(len(run_slice), a_start + 60)
        t_a = t_full[a_start:a_end]
        tput_a = run_slice[TARGET_COL].values[a_start:a_end]
        yt_a = y_t[a_start:a_end]
        yp_a = y_p[a_start:a_end]
        conf_a = conf[a_start:a_end]

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
        fig.suptitle(f"Offline Trace Replay Demo — Held-Out Run {run_id} ({model_name})", fontsize=12)

        ax1.set_xlim(t_a[0], t_a[-1])
        ax1.set_ylim(0, max(tput_a.max() * 1.1, q2 + 100))
        ax1.axhline(q1, color="orange", linestyle="--", alpha=0.6, label=f"Low/Med ({q1:.0f})")
        ax1.axhline(q2, color="green", linestyle="--", alpha=0.6, label=f"Med/High ({q2:.0f})")
        ax1.set_ylabel("Throughput (Mbps)")
        ax1.grid(alpha=0.3)
        line_tput, = ax1.plot([], [], color="tab:blue", linewidth=1.8, label="Actual Throughput")
        ax1.legend(loc="upper right", fontsize=8)

        ax2.set_xlim(t_a[0], t_a[-1])
        ax2.set_ylim(-0.3, 2.4)
        ax2.set_yticks([0, 1, 2])
        ax2.set_yticklabels(CLASS_NAMES)
        ax2.set_xlabel("Time Step (seconds)")
        ax2.set_ylabel("Class")
        ax2.grid(alpha=0.3)
        line_true, = ax2.step([], [], where="post", color="black", linewidth=2, label="True Next Band")
        line_pred, = ax2.step([], [], where="post", color="tab:red", linestyle="--", linewidth=1.8, label="Predicted")
        status_txt = ax2.text(0.02, 0.85, "", transform=ax2.transAxes, fontsize=9,
                              bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
        ax2.legend(loc="upper right", fontsize=8)

        def update(frame):
            i = frame + 1
            line_tput.set_data(t_a[:i], tput_a[:i])
            line_true.set_data(t_a[:i], yt_a[:i])
            line_pred.set_data(t_a[:i], yp_a[:i])
            match = "MATCH" if yt_a[frame] == yp_a[frame] else "MISS"
            status_txt.set_text(
                f"t={t_a[frame]}s | True: {CLASS_NAMES[yt_a[frame]]} | "
                f"Pred: {CLASS_NAMES[yp_a[frame]]} ({conf_a[frame]*100:.0f}% conf) [{match}]"
            )
            return line_tput, line_true, line_pred, status_txt

        anim = FuncAnimation(fig, update, frames=len(t_a), interval=200, blit=False)
        gif_path = OUT_DIR / "trace_replay_demo.gif"
        anim.save(gif_path, writer=PillowWriter(fps=5))
        plt.close()
        print(f"Saved: {gif_path.name} (ready for your video presentation)")
    except Exception as e:
        print(f"Skipped GIF generation ({e}). Install pillow (`pip install pillow`) to enable it.")


def main():
    df = pd.read_csv(CSV_PATH)
    df = clean_sensor_quirks(df)

    # Step 2. Splite by whole runs first 
    unique_runs = df[RUN_COL].unique()
    split_idx = int(len(unique_runs) * 0.8)
    train_runs = unique_runs[:split_idx]
    test_runs = unique_runs[split_idx:]

    train_df = df[df[RUN_COL].isin(train_runs)].copy()
    test_df = df[df[RUN_COL].isin(test_runs)].copy()
    print(f"Train runs: {len(train_runs)} ({len(train_df):,} rows) | "
          f"Test runs: {len(test_runs)} ({len(test_df):,} rows)")

    # Step 3. Define class thresholds on training data only
    if USE_PAPER_CUTOFFS:
        q1, q2 = 300.0, 700.0
    else:
        q1, q2 = train_df[TARGET_COL].quantile([0.33, 0.67]).values
    print(f"Class thresholds -> Low: <{q1:.1f}, Med: {q1:.1f}-{q2:.1f}, High: >{q2:.1f} Mbps")

    # Step 4. Feature engineering and encoding
    train_feat = build_features(train_df, q1, q2)
    test_feat = build_features(test_df, q1, q2)
    X_train, y_train, X_test, y_test = prepare_matrices(train_feat, test_feat)
    print(f"Total encoded features: {X_train.shape[1]}")

    # Step 5. Persistence baseline 
    y_pred_base = test_feat["curr_band"].astype(int).values
    print("\n=== Persistence Baseline ===")
    print(f"Macro-F1: {f1_score(y_test, y_pred_base, average='macro'):.4f}")
    print(classification_report(y_test, y_pred_base, target_names=CLASS_NAMES))

    # Step 6. Train AI models
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=14, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=5, random_state=42
        ),
    }

    best_name, best_f1, best_clf, best_preds, best_proba = None, -1.0, None, None, None
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        proba = clf.predict_proba(X_test)
        macro_f1 = f1_score(y_test, preds, average="macro")
        print(f"\n=== {name} ===")
        print(f"Macro-F1: {macro_f1:.4f}")
        print(classification_report(y_test, preds, target_names=CLASS_NAMES))
        if macro_f1 > best_f1:
            best_name, best_f1, best_clf, best_preds, best_proba = name, macro_f1, clf, preds, proba

    # Step 7. Hard condition stress testing 
    print(f"\n=== Hard-Condition Stress Tests (Baseline vs. {best_name}) ===")
    evaluate_slice("All Test Samples", y_test, y_pred_base, best_preds, best_name)

    # Transitions only (where next_band != curr_band)
    trans_mask = (y_test != y_pred_base)
    evaluate_slice("Band Transitions Only", y_test[trans_mask], y_pred_base[trans_mask], best_preds[trans_mask], best_name)

    # Walking vs. Driving
    if "mobility_mode" in test_feat.columns:
        for mode in sorted(test_feat["mobility_mode"].dropna().unique()):
            m_mask = (test_feat["mobility_mode"] == mode).values
            evaluate_slice(f"Mobility: {mode}", y_test[m_mask], y_pred_base[m_mask], best_preds[m_mask], best_name)

    # Step 8. Generate Report and video figures
    print(f"\n=== Generating Report & Video Assets in {OUT_DIR.name}/ ===")
    save_confusion_matrices(y_test, y_pred_base, best_preds, best_name)
    save_feature_importance(best_clf, X_train.columns, best_name)
    save_failure_zoom_and_replay(test_feat, y_test, best_preds, best_proba, q1, q2, best_name)


if __name__ == "__main__":
    main()
