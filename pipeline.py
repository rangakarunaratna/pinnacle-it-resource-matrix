"""Analysis pipeline for the Pinnacle IT Resource Matrix app (MAIC01802 Assessment 2).

Each function is the same code as one step of the Step 2 Analysis notebook (version 5.2),
so the app reproduces the Colab results with the same seeds. Kept separate from the
screen code (app.py) so it can be tested on its own.
Hareen Ranga Karunaratna (ID 737219080)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, label_binarize
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             roc_auc_score, roc_curve, auc)

RAW_FILE = "pinnacle_raw_it_resource_matrix_10000.csv"
TARGET = "recommended_corporate_pathway"
RULE_COL = "rule_label_before_noise"
NAVY = "#1B365D"

CANON_ROLES = ["Software Engineer", "IT Support Specialist", "Systems Administrator", "Systems Analyst",
               "DevOps Engineer", "IT Security Analyst", "Network Administrator",
               "Database Administrator (DBA)", "Cloud Solutions Architect"]
CANON_BANDS = ["B1", "B2", "B3", "B4", "B5"]
CANON_EMP = ["Full-Time", "Contract"]

NUM_FEATURES = [
    "experience_gap_years", "knowledge_gap_pct", "last_year_kpi_rating",
    "sla_breach_rate_pct", "weekly_utilization_pct", "fy_csat_score",
    "ctc_vs_market_ratio", "task_quality_score", "goal_achievement_pct",
    "monthly_overtime_hours", "employee_satisfaction_score", "burnout_risk_index",
    "training_completion_rate_pct", "nlp_soft_skill_score"]
CAT_FEATURES = ["job_band", "employment_type", "education_level"]
FEATURES = NUM_FEATURES + CAT_FEATURES

SHORT = {"Pathway 1: Upskill Employee (Training Program)": "P1 Upskill",
         "Pathway 2: Split Role / Outsource Augmentation": "P2 Split/Augment",
         "Pathway 3: Offer VRS & Replace/Augment": "P3 VRS/Replace",
         "Retain & Assign as Change Champion": "Retain Champion"}
PALETTE = {"Pathway 1: Upskill Employee (Training Program)": "#2B6CB0",
           "Pathway 2: Split Role / Outsource Augmentation": "#D69E2E",
           "Pathway 3: Offer VRS & Replace/Augment": "#C53030",
           "Retain & Assign as Change Champion": "#2F855A"}
SHORT_MAP = {"Pathway 1: Upskill Employee (Training Program)": "P1: Upskill Staff",
             "Pathway 2: Split Role / Outsource Augmentation": "P2: Split/Augment",
             "Pathway 3: Offer VRS & Replace/Augment": "P3: VRS & Replace",
             "Retain & Assign as Change Champion": "Retain: Champion"}
SHORT_PAL = {SHORT_MAP[k]: v for k, v in PALETTE.items()}
ORDER = ["P2: Split/Augment", "P1: Upskill Staff", "P3: VRS & Replace", "Retain: Champion"]
RF_NAME = "Random Forest (Primary, n=300)"
KNN_NAME = "K-Nearest Neighbors (Comparison, k=9)"


# ------------------------------------------------------------------ Step 1
def audit_counts(df):
    """Counts each data quality issue in a dataframe (raw or deduplicated)."""
    ctc_str = df["current_annual_ctc_nzd"].astype(str).str.contains(r"[$,]", regex=True)
    str_err = (~df["employment_type"].isin(CANON_EMP)) | (~df["job_band"].isin(CANON_BANDS)) | (~df["role_title"].isin(CANON_ROLES))
    tickets = df["tickets_closed_ontime_per_month"] > df["tickets_assigned_per_month"]
    oor = ((df["weekly_utilization_pct"] > 1.30) | (df["weekly_utilization_pct"] < 0.20) |
           (df["fy_csat_score"] > 100) | (df["fy_csat_score"] < 0) |
           (df["last_year_kpi_rating"] > 5) | (df["last_year_kpi_rating"] < 1) |
           (df["knowledge_gap_pct"] > 1) | (df["knowledge_gap_pct"] < 0))
    return {"Currency strings": int(ctc_str.sum()), "Inconsistent strings (rows)": int(str_err.sum()),
            "Ticket discrepancies": int(tickets.sum()), "Out-of-range (rows)": int(oor.sum()),
            "Missing cells": int(df.isnull().sum().sum())}


def step1_load(path=RAW_FILE):
    df_raw = pd.read_csv(path)
    uniq = df_raw.drop_duplicates(keep="first")
    audit = pd.DataFrame({"Raw file (10,120 rows)": audit_counts(df_raw),
                          "After deduplication (10,000 rows)": audit_counts(uniq)})
    m = uniq.isnull().sum()
    missing = m[m > 0].rename("Missing cells").to_frame()
    return {"df_raw": df_raw, "duplicates": int(df_raw.duplicated().sum()), "unique": len(uniq),
            "audit": audit, "missing": missing}


# ------------------------------------------------------------------ Step 2
def step2_clean(df_raw):
    n_dups = int(df_raw.duplicated(keep="first").sum())
    df = df_raw.drop_duplicates(keep="first").copy()
    before = audit_counts(df)

    df["current_annual_ctc_nzd"] = (df["current_annual_ctc_nzd"].astype(str)
                                    .str.replace("$", "", regex=False).str.replace(",", "", regex=False)
                                    .str.strip().astype(float))
    df["current_monthly_ctc_nzd"] = (df["current_annual_ctc_nzd"] / 12.0).round(2)
    df["ctc_vs_market_ratio"] = (df["current_annual_ctc_nzd"] / df["market_benchmark_annual_ctc_nzd"]).round(3)

    role_lookup = {r.lower(): r for r in CANON_ROLES}
    role_lookup.update({"software eng.": "Software Engineer"})
    df["role_title"] = df["role_title"].astype(str).str.strip().str.lower().map(role_lookup)
    df["job_band"] = df["job_band"].astype(str).str.strip().str.upper().replace({"BAND-4": "B4"})
    df["employment_type"] = (df["employment_type"].astype(str).str.strip().str.lower()
                             .replace({"full-time": "Full-Time", "full time": "Full-Time", "contract": "Contract"}))

    bad = df["tickets_closed_ontime_per_month"] > df["tickets_assigned_per_month"]
    df.loc[bad, "tickets_closed_ontime_per_month"] = (df.loc[bad, "tickets_assigned_per_month"] * 0.82).round().astype(int)
    df["tickets_breached_per_month"] = df["tickets_assigned_per_month"] - df["tickets_closed_ontime_per_month"]
    df["sla_breach_rate_pct"] = (df["tickets_breached_per_month"] / df["tickets_assigned_per_month"]).round(3)

    for col, lo, hi in [("weekly_utilization_pct", 0.20, 1.30), ("fy_csat_score", 0.0, 100.0),
                        ("last_year_kpi_rating", 1.0, 5.0), ("knowledge_gap_pct", 0.0, 1.0)]:
        df.loc[(df[col] > hi) | (df[col] < lo), col] = np.nan

    after = audit_counts(df)
    summary = pd.DataFrame([
        {"Stage": "2A Deduplication", "Issue": "Duplicate export rows", "Found": n_dups, "Remaining": str(int(df.duplicated().sum()))},
        {"Stage": "2B Currency scrubbing", "Issue": "Salary stored as text ($, commas)", "Found": before["Currency strings"], "Remaining": str(after["Currency strings"])},
        {"Stage": "2C String standardisation", "Issue": "Inconsistent role/band/employment text (rows)", "Found": before["Inconsistent strings (rows)"], "Remaining": str(after["Inconsistent strings (rows)"])},
        {"Stage": "2D Ticket repair", "Issue": "Closed on time > assigned", "Found": before["Ticket discrepancies"], "Remaining": str(after["Ticket discrepancies"])},
        {"Stage": "2E Outlier quarantine", "Issue": "Impossible values (rows)", "Found": before["Out-of-range (rows)"], "Remaining": str(after["Out-of-range (rows)"])},
        {"Stage": "2F Pipeline imputation", "Issue": "Missing cells (incl. quarantined)", "Found": before["Missing cells"], "Remaining": f'{after["Missing cells"]} (imputed in training pipeline)'},
    ])
    return df, summary


# ------------------------------------------------------------------ Step 3
KEY_VARS = ["experience_gap_years", "knowledge_gap_pct", "last_year_kpi_rating", "weekly_utilization_pct",
            "sla_breach_rate_pct", "fy_csat_score", "task_quality_score", "burnout_risk_index"]


def step3_audit(df):
    ranges = df[KEY_VARS].describe().T[["min", "50%", "max"]].round(3).rename(columns={"50%": "median"})
    chk = {
        "experience_gap = max(0, required - current)": np.isclose(df["experience_gap_years"], (df["required_years_experience"] - df["current_years_experience"]).clip(lower=0), atol=0.051),
        "monthly CTC = annual / 12": np.isclose(df["current_monthly_ctc_nzd"], (df["current_annual_ctc_nzd"] / 12).round(2), atol=0.01),
        "tickets assigned = closed on time + breached": (df["tickets_assigned_per_month"] == df["tickets_closed_ontime_per_month"] + df["tickets_breached_per_month"]),
    }
    checks = pd.DataFrame({"Rule": list(chk), "Rows that pass": [f"{np.mean(v):.1%}" for v in chk.values()]})
    prof = df.groupby(TARGET).agg(
        Records=("employee_id", "count"), KPI=("last_year_kpi_rating", "median"), Knowledge_gap=("knowledge_gap_pct", "median"),
        Utilisation=("weekly_utilization_pct", "median"), SLA_breach=("sla_breach_rate_pct", "median"), CSAT=("fy_csat_score", "median"))
    prof["Share_%"] = (prof["Records"] / len(df) * 100).round(2)
    fig = plt.figure(figsize=(9, 7))
    sns.heatmap(df[KEY_VARS].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.75})
    plt.title("Correlation Matrix of Key Variables (n = 10,000 Cleansed Records)", fontweight="bold")
    plt.tight_layout()
    return ranges, checks, prof.round(3), fig


# ------------------------------------------------------------------ Step 4
def step4_train(df):
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUM_FEATURES),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_FEATURES)])
    models = {RF_NAME: RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=42,
                                              class_weight="balanced", n_jobs=-1),
              KNN_NAME: KNeighborsClassifier(n_neighbors=9, weights="distance")}
    classes = sorted(y.unique())
    y_test_bin = label_binarize(y_test, classes=classes)
    results = {}
    for name, est in models.items():
        pipe = Pipeline([("prep", pre), ("model", est)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)
        rep = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True, zero_division=0)).T.round(3)
        results[name] = {"pipe": pipe, "y_pred": y_pred, "y_prob": y_prob, "acc": accuracy_score(y_test, y_pred),
                         "auc": roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr"), "report": rep}
    return {"results": results, "X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
            "classes": classes, "y_test_bin": y_test_bin}


# ------------------------------------------------------------------ Step 5
def step5_charts(t):
    res, classes, y_test = t["results"], t["classes"], t["y_test"]
    labels = [SHORT[c] for c in classes]
    names = list(res)
    fig_cm, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, name, cmap in zip(axes, names, ["Blues", "Oranges"]):
        cm = confusion_matrix(y_test, res[name]["y_pred"], labels=classes)
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
        ax.set_title(f"{name.split(' (')[0]}  |  Accuracy {res[name]['acc']:.2%}", fontweight="bold")
        ax.set_xlabel("Predicted pathway"); ax.set_ylabel("Actual pathway")
    plt.tight_layout()

    fig_roc, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, name in zip(axes, names):
        prob = res[name]["y_prob"]
        for i, c in enumerate(classes):
            fpr, tpr, _ = roc_curve(t["y_test_bin"][:, i], prob[:, i])
            ax.plot(fpr, tpr, lw=2, label=f"{SHORT[c]} (AUC = {auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(f"{name.split(' (')[0]}  |  Macro AUC {res[name]['auc']:.4f}", fontweight="bold")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()

    rf = res[RF_NAME]["pipe"]
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=feature_names(rf)).sort_values(ascending=False)
    fig_imp = plt.figure(figsize=(10, 6))
    imp.head(10)[::-1].mul(100).plot(kind="barh", color="#2B6CB0")
    plt.xlabel("Gini importance (%)"); plt.title("Top 10 Random Forest Feature Importances", fontweight="bold")
    plt.tight_layout()
    imp_tbl = (imp.head(10) * 100).round(2).rename("Gini importance (%)").to_frame()
    return fig_cm, fig_roc, fig_imp, imp_tbl


def feature_names(pipe):
    return [f.replace("num__", "").replace("cat__", "") for f in pipe.named_steps["prep"].get_feature_names_out()]


# ------------------------------------------------------------------ Step 6
def step6_shap(t):
    import shap
    rf = t["results"][RF_NAME]["pipe"]
    names = feature_names(rf)
    Xt = rf.named_steps["prep"].transform(t["X_test"])
    Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
    X_shap = pd.DataFrame(Xt, columns=names).sample(n=500, random_state=42)
    sv = shap.TreeExplainer(rf.named_steps["model"]).shap_values(X_shap)
    sv_list = [sv[:, :, i] for i in range(sv.shape[2])] if isinstance(sv, np.ndarray) and sv.ndim == 3 else list(sv)
    rf_classes = list(rf.named_steps["model"].classes_)
    mean_abs = pd.DataFrame({SHORT[c]: np.abs(sv_list[i]).mean(axis=0) for i, c in enumerate(rf_classes)}, index=names)
    mean_abs["Total"] = mean_abs.sum(axis=1)
    top = mean_abs.sort_values("Total", ascending=False).head(10)

    top.drop(columns="Total")[::-1].plot(kind="barh", stacked=True, figsize=(10, 6),
                                         color=["#2B6CB0", "#D69E2E", "#C53030", "#2F855A"])
    plt.xlabel("Mean |SHAP value| (contribution to the predicted probability)")
    plt.title("SHAP Global Feature Importance by Pathway (Random Forest, 500 test records)", fontweight="bold")
    plt.tight_layout()
    fig_bar = plt.gcf()

    i_vrs = rf_classes.index("Pathway 3: Offer VRS & Replace/Augment")
    plt.figure()
    shap.summary_plot(sv_list[i_vrs], X_shap, max_display=10, show=False)
    plt.title("SHAP Beeswarm: Drivers of the 'P3 VRS/Replace' Prediction", fontweight="bold")
    plt.tight_layout()
    fig_bee = plt.gcf()
    return top.round(4), fig_bar, fig_bee


# ------------------------------------------------------------------ Step 7
def plot_frame(df):
    p = df.copy()
    for c in ["weekly_utilization_pct", "fy_csat_score", "last_year_kpi_rating", "knowledge_gap_pct",
              "task_quality_score", "goal_achievement_pct"]:
        p[c] = p[c].fillna(p[c].median())
    p["education_level"] = p["education_level"].fillna(p["education_level"].mode()[0])
    p["Short_Pathway"] = p[TARGET].map(SHORT_MAP)
    return p


def step7_dashboard(df):
    df_plot = plot_frame(df)
    fig = plt.figure(figsize=(18.5, 13.5))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.52)

    ax1 = fig.add_subplot(gs[0, 0])
    counts = df_plot["Short_Pathway"].value_counts().reindex(ORDER)
    _, _, autotexts = ax1.pie(
        counts.values, labels=counts.index,
        autopct=lambda pct: f"{pct:.1f}%\n({int(round(pct / 100. * sum(counts.values))):,})",
        startangle=140, colors=[SHORT_PAL[k] for k in ORDER], pctdistance=0.76,
        wedgeprops=dict(width=0.44, edgecolor="white", linewidth=2),
        textprops=dict(fontsize=9.5, fontweight="bold", color="#1A202C"))
    for at in autotexts:
        at.set_color("white"); at.set_fontsize(8.5)
    ax1.text(0, 0, f"Enterprise IT\nn = {len(df_plot):,}", ha="center", va="center", fontsize=11, fontweight="bold", color=NAVY)
    ax1.set_title("1. Holistic Workforce Classification Breakdown (Pie/Donut)", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)

    ax2 = fig.add_subplot(gs[0, 1])
    df_plot["Tech_Capability_Pct"] = (1.0 - df_plot["knowledge_gap_pct"]) * 100.0
    df_plot["Delivery_Productivity_Idx"] = ((df_plot["last_year_kpi_rating"] / 5.0) * 50.0) + ((1.0 - df_plot["sla_breach_rate_pct"]) * 50.0)
    sample_q = df_plot.sample(n=1500, random_state=42)
    cap_thresh, prod_thresh = 75.0, 76.0
    ax2.axvspan(cap_thresh, 102, ymin=0.52, ymax=1.0, color="#C6F6D5", alpha=0.28)
    ax2.axvspan(25, cap_thresh, ymin=0.52, ymax=1.0, color="#BEE3F8", alpha=0.28)
    ax2.axvspan(cap_thresh, 102, ymin=0.0, ymax=0.52, color="#FEFCBF", alpha=0.35)
    ax2.axvspan(25, cap_thresh, ymin=0.0, ymax=0.52, color="#FED7D7", alpha=0.28)
    for pw in ORDER:
        sub = sample_q[sample_q["Short_Pathway"] == pw]
        ax2.scatter(sub["Tech_Capability_Pct"], sub["Delivery_Productivity_Idx"], label=pw, color=SHORT_PAL[pw], alpha=0.72, s=22, edgecolors="none")
    ax2.axvline(cap_thresh, color="#2D3748", linestyle="--", lw=1.3)
    ax2.axhline(prod_thresh, color="#2D3748", linestyle="--", lw=1.3)
    ax2.text(99.5, 95.5, "Q1: READY CHAMPIONS\n(High Tech Fit + Productive)", ha="right", va="top", fontsize=8, fontweight="bold", color="#22543D")
    ax2.text(28.5, 95.5, "Q2: UPSKILL PRIORITY\n(Productive, Skill Gap)", ha="left", va="top", fontsize=8, fontweight="bold", color="#2A4365")
    ax2.text(99.5, 53.5, "Q3: OVERLOADED / SPLIT\n(Capable, Ticket Bottleneck)", ha="right", va="bottom", fontsize=8, fontweight="bold", color="#744210")
    ax2.text(28.5, 53.5, "Q4: VRS / REPLACE RISK\n(Skill Gap + SLA/KPI Lag)", ha="left", va="bottom", fontsize=8, fontweight="bold", color="#822727")
    ax2.set_xlim(27, 101); ax2.set_ylim(52, 97)
    ax2.set_xlabel("Technical Landscape Capability Score (100% - Knowledge Gap %)", fontsize=9.5)
    ax2.set_ylabel("Productive Service Delivery Index (KPI + SLA On-Time)", fontsize=9.5)
    ax2.set_title("2. Four-Quadrant Holistic Team Placement Matrix", fontsize=11.5, fontweight="bold", color=NAVY, pad=12)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=8.5, frameon=True)
    ax2.grid(alpha=0.2)

    ax3 = fig.add_subplot(gs[1, 0])
    role_cost = pd.DataFrame(index=df_plot["role_title"].unique())
    for r in role_cost.index:
        sub = df_plot[df_plot["role_title"] == r]
        int_24 = (sub["current_annual_ctc_nzd"].mean() * 2) / 1000.0
        out_24 = (sub["outsource_monthly_charge_nzd"].mean() * 24) / 1000.0
        net = sub["net_24mo_financial_impact_nzd"].mean() / 1000.0
        role_cost.loc[r, "Internal_24M"] = int_24
        role_cost.loc[r, "Hybrid_Recommended_24M"] = max(int_24 * 0.92, out_24 - net - 35.0)
        role_cost.loc[r, "Full_Outsource_24M"] = out_24
    role_cost = role_cost.sort_values("Full_Outsource_24M", ascending=True)
    y_r, h = np.arange(len(role_cost)), 0.27
    ax3.barh(y_r - h, role_cost["Internal_24M"], height=h, color="#2B6CB0", label="Internal Base CTC (24-Mo)")
    ax3.barh(y_r, role_cost["Hybrid_Recommended_24M"], height=h, color="#2F855A", label="AI Recommended Pathway (24-Mo)")
    ax3.barh(y_r + h, role_cost["Full_Outsource_24M"], height=h, color="#C53030", label="Full External Outsource (24-Mo)")
    ax3.set_yticks(y_r); ax3.set_yticklabels(role_cost.index, fontsize=8.8)
    ax3.set_xlabel("24-Month Total Cost per Role ($ Thousands NZD)", fontsize=9.5)
    ax3.set_title("3. Internal Team vs. Recommended Hybrid vs. Full Outsourcing Cost (24-Mo)", fontsize=11, fontweight="bold", color=NAVY, pad=12)
    ax3.legend(fontsize=8, loc="lower right"); ax3.grid(axis="x", alpha=0.2)

    ax4 = fig.add_subplot(gs[1, 1])
    ct = (pd.crosstab(df_plot["role_title"], df_plot["Short_Pathway"], normalize="index") * 100.0)[ORDER].reindex(role_cost.index)
    left = np.zeros(len(ct))
    for pw in ORDER:
        vals = ct[pw].values
        ax4.barh(ct.index, vals, left=left, color=SHORT_PAL[pw], edgecolor="white", height=0.65)
        for i, v in enumerate(vals):
            if v >= 11.0:
                ax4.text(left[i] + v / 2, i, f"{v:.0f}%", va="center", ha="center", fontsize=8, fontweight="bold", color="white")
        left += vals
    ax4.set_xlim(0, 100)
    ax4.set_xlabel("Share of Role Workforce (%)", fontsize=9.5)
    ax4.set_title("4. Advisable Corporate Pathway Mix by IT Landscape Role (%)", fontsize=11, fontweight="bold", color=NAVY, pad=12)
    ax4.grid(axis="x", alpha=0.2)

    money = df.groupby(TARGET)["net_24mo_financial_impact_nzd"].agg(["count", "sum"])
    money.index = money.index.map(SHORT)
    money.columns = ["Employees", "Net 24-month impact (NZD)"]
    money.loc["Total"] = money.sum()
    money["Employees"] = money["Employees"].astype(int)
    money["Net 24-month impact (NZD)"] = money["Net 24-month impact (NZD)"].map(lambda v: f"{v:,.0f}")
    return fig, money


# ------------------------------------------------------------------ Step 8
def transparency_card(label, role, band, kpi, gap, util, sla, pred_class, probs, classes):
    cap = (1.0 - gap) * 100.0
    prod = ((kpi / 5.0) * 50.0) + ((1.0 - sla) * 50.0)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    fig.suptitle(f"EMPLOYEE TRANSPARENCY AND EXPLAINABILITY REPORT: {label} ({role}, Band {band})\n"
                 f"Model Decision: {pred_class}  |  Confidence: {max(probs) * 100:.1f}%",
                 fontsize=11.5, fontweight="bold", color=NAVY, y=1.04)
    ax = axes[0]
    ax.axvspan(75, 102, ymin=0.52, ymax=1.0, color="#C6F6D5", alpha=0.35)
    ax.axvspan(25, 75, ymin=0.52, ymax=1.0, color="#BEE3F8", alpha=0.35)
    ax.axvspan(75, 102, ymin=0.0, ymax=0.52, color="#FEFCBF", alpha=0.40)
    ax.axvspan(25, 75, ymin=0.0, ymax=0.52, color="#FED7D7", alpha=0.35)
    ax.axvline(75.0, color="#2D3748", linestyle="--", lw=1.2)
    ax.axhline(76.0, color="#2D3748", linestyle="--", lw=1.2)
    ax.scatter([cap], [prod], color="#E53E3E", s=240, marker="*", edgecolor="black", linewidth=1.2, zorder=5, label=f"{label} position")
    ax.annotate(f"{label}\n(Tech Fit: {cap:.1f}%, Prod: {prod:.1f})", xy=(cap, prod),
                xytext=(max(29, cap - 18), min(91, prod + 5)), fontsize=8.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1A202C", lw=1.0))
    ax.text(99, 95, "Q1: Champion", ha="right", va="top", fontsize=7.5, fontweight="bold", color="#22543D")
    ax.text(28, 95, "Q2: Upskill", ha="left", va="top", fontsize=7.5, fontweight="bold", color="#2A4365")
    ax.text(99, 54, "Q3: Split/Load", ha="right", va="bottom", fontsize=7.5, fontweight="bold", color="#744210")
    ax.text(28, 54, "Q4: VRS/Gap", ha="left", va="bottom", fontsize=7.5, fontweight="bold", color="#822727")
    ax.set_xlim(27, 101); ax.set_ylim(52, 97)
    ax.set_xlabel("Technical Capability Score (%)"); ax.set_ylabel("Productive Delivery Index")
    ax.set_title("A. Quadrant Placement vs. Team", fontweight="bold", fontsize=10); ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    m_labels = [f"Last-Yr KPI ({kpi:.2f} vs 3.28 rule)", f"Tech Fit ({cap:.1f}% vs 82% rule)",
                f"Weekly Util ({util * 100:.1f}% vs 90% cap)", f"SLA Breach ({sla * 100:.1f}% vs 20% cap)"]
    ratios = [(kpi / 3.28) * 100, (cap / 82.0) * 100, (util / 0.90) * 100, (sla / 0.20) * 100]
    cols = ["#C53030" if kpi <= 3.28 else "#2B6CB0", "#319795",
            "#D69E2E" if util > 0.90 else "#2F855A", "#C53030" if sla > 0.20 else "#2F855A"]
    y = np.arange(4)
    ax.barh(y, ratios, color=cols, height=0.55)
    ax.axvline(100.0, color="#C53030", linestyle="--", lw=1.3, label="Decision rule threshold (100%)")
    ax.set_yticks(y); ax.set_yticklabels(m_labels, fontsize=8.2); ax.invert_yaxis()
    ax.set_xlabel("% of decision rule threshold")
    ax.set_title("B. Personal Metrics vs. Decision Rule Thresholds", fontweight="bold", fontsize=10)
    ax.set_xlim(0, max(145, max(ratios) + 15)); ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="x", alpha=0.2)

    ax = axes[2]
    s_cls = [SHORT_MAP[c] for c in classes]
    y = np.arange(len(s_cls))
    bars = ax.barh(y, np.asarray(probs) * 100, color=[SHORT_PAL[s] for s in s_cls], height=0.52)
    ax.set_yticks(y); ax.set_yticklabels(s_cls, fontsize=8.8, fontweight="bold"); ax.invert_yaxis(); ax.set_xlim(0, 112)
    for b in bars:
        w = b.get_width()
        ax.text(w + 1.5, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Random Forest Probability (%)")
    ax.set_title("C. Pathway Probability Breakdown", fontweight="bold", fontsize=10); ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    return fig


def explain_by_id(rf, df, emp_id):
    """Explains one employee; uses the median-filled copy only for drawing, as in the notebook."""
    row = plot_frame(df).loc[df["employee_id"] == emp_id].iloc[0]
    X = df.loc[df["employee_id"] == emp_id, FEATURES]
    pred, probs = rf.predict(X)[0], rf.predict_proba(X)[0]
    return transparency_card(emp_id, row["role_title"], row["job_band"], row["last_year_kpi_rating"],
                             row["knowledge_gap_pct"], row["weekly_utilization_pct"], row["sla_breach_rate_pct"],
                             pred, probs, rf.classes_)


def simulate(rf, label, role, band, exp_gap, gap, kpi, sla, util, csat):
    X = pd.DataFrame([{
        "experience_gap_years": exp_gap, "knowledge_gap_pct": gap, "last_year_kpi_rating": kpi,
        "sla_breach_rate_pct": sla, "weekly_utilization_pct": util, "fy_csat_score": csat,
        "ctc_vs_market_ratio": 1.03, "task_quality_score": 74.0, "goal_achievement_pct": 75.0,
        "monthly_overtime_hours": 14.0, "employee_satisfaction_score": 3.3,
        "burnout_risk_index": round(util * 0.45 + sla * 0.30 + 0.08, 3),
        "training_completion_rate_pct": 78.0, "nlp_soft_skill_score": 74.0,
        "job_band": band, "employment_type": "Full-Time", "education_level": "Bachelor's"}])
    pred, probs = rf.predict(X)[0], rf.predict_proba(X)[0]
    return transparency_card(label, role, band, kpi, gap, util, sla, pred, probs, rf.classes_)


# ------------------------------------------------------------------ Steps 9 and 10
def standardise(df):
    """Applies the input-side cleansing stages so an uploaded file matches the training format."""
    df = df.copy()
    if "current_annual_ctc_nzd" in df:
        df["current_annual_ctc_nzd"] = pd.to_numeric(df["current_annual_ctc_nzd"].astype(str)
                                                     .str.replace("$", "", regex=False).str.replace(",", "", regex=False), errors="coerce")
    if "role_title" in df:
        lookup = {r.lower(): r for r in CANON_ROLES}
        lookup["software eng."] = "Software Engineer"
        df["role_title"] = df["role_title"].astype(str).str.strip().str.lower().map(lookup).fillna(df["role_title"])
    if "job_band" in df:
        df["job_band"] = df["job_band"].astype(str).str.strip().str.upper().replace({"BAND-4": "B4"})
    if "employment_type" in df:
        df["employment_type"] = (df["employment_type"].astype(str).str.strip().str.lower()
                                 .replace({"full-time": "Full-Time", "full time": "Full-Time", "contract": "Contract"}))
    for col, lo, hi in [("weekly_utilization_pct", 0.20, 1.30), ("fy_csat_score", 0, 100),
                        ("last_year_kpi_rating", 1, 5), ("knowledge_gap_pct", 0, 1)]:
        if col in df:
            df.loc[(df[col] > hi) | (df[col] < lo), col] = np.nan
    return df


def check_input(df):
    """Returns (missing model columns, answer columns found in the file)."""
    return [c for c in FEATURES if c not in df.columns], [c for c in (TARGET, RULE_COL) if c in df.columns]


def blind_predict(results, df):
    """Predicts with both models. Returns the Random Forest prediction table and the KNN predictions."""
    X = df[FEATURES]
    rf = results[RF_NAME]["pipe"]
    prob = rf.predict_proba(X)
    out = pd.DataFrame({"employee_id": df["employee_id"].values if "employee_id" in df else np.arange(1, len(df) + 1)})
    if "role_title" in df:
        out["role_title"] = df["role_title"].values
    out["predicted_pathway"] = rf.predict(X)
    out["confidence_pct"] = (prob.max(axis=1) * 100).round(1)
    for i, c in enumerate(rf.classes_):
        out[f"prob_{SHORT[c]}"] = (prob[:, i] * 100).round(1)
    out_knn = pd.DataFrame({"employee_id": out["employee_id"], "predicted_pathway": results[KNN_NAME]["pipe"].predict(X)})
    return out, out_knn


def score(pred_rf, pred_knn, key):
    """Compares the predictions with the answer key, matched on employee_id."""
    m = pred_rf.merge(key, on="employee_id", how="inner")
    mk = pred_knn.merge(key, on="employee_id", how="inner")
    classes = sorted(m[TARGET].unique())
    rows = []
    for name, d in (("Random Forest", m), ("K-Nearest Neighbors", mk)):
        r = {"Model": name, "Accuracy vs given labels": f"{accuracy_score(d[TARGET], d['predicted_pathway']):.2%}"}
        if RULE_COL in d:
            r["Accuracy vs rule decisions (before 7.5% noise)"] = f"{accuracy_score(d[RULE_COL], d['predicted_pathway']):.2%}"
        rows.append(r)
    res = {"matched": len(m), "accuracy": accuracy_score(m[TARGET], m["predicted_pathway"]),
           "table": pd.DataFrame(rows), "classes": classes,
           "cm": confusion_matrix(m[TARGET], m["predicted_pathway"], labels=classes),
           "report": pd.DataFrame(classification_report(m[TARGET], m["predicted_pathway"], output_dict=True,
                                                        zero_division=0)).T.round(3),
           "merged": m}
    if RULE_COL in m:
        res["rule_accuracy"] = accuracy_score(m[RULE_COL], m["predicted_pathway"])
        res["ceiling"] = (m[TARGET] == m[RULE_COL]).mean()
    return res


def blind_cm_figure(res, set_name):
    labels = [SHORT[c] for c in res["classes"]]
    fig = plt.figure(figsize=(7.5, 6))
    sns.heatmap(res["cm"], annot=True, fmt="d", cmap="Greens", xticklabels=labels, yticklabels=labels, cbar=False)
    plt.title(f"Blind Validation, {set_name} (n = {res['matched']:,}): Random Forest Accuracy {res['accuracy']:.2%}", fontweight="bold")
    plt.xlabel("Predicted pathway"); plt.ylabel("Actual pathway (answer key)")
    plt.tight_layout()
    return fig
