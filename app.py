"""Pinnacle IT Resource Matrix: guided walkthrough and blind model test
MAIC01802 AI for IT Professionals, Assessment 2
Hareen Ranga Karunaratna (ID 737219080)

Runs the Step 2 Analysis notebook (version 5.2) live, one step per screen, then a blind test
on a file the model has never seen, then a comparison with the separate answer key.

Run locally:  streamlit run app.py
"""
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import streamlit as st

import pipeline as p

st.set_page_config(page_title="Pinnacle IT Resource Matrix", layout="wide")

STEPS = [
    "Welcome",
    "Step 1: Load the raw data",
    "Step 2: Cleanse the data",
    "Step 3: Data audit",
    "Step 4: Train the models",
    "Step 5: Evaluation charts",
    "Step 6: SHAP explainability",
    "Step 7: Executive dashboard",
    "Step 8: Explain one employee",
    "Step 9: Blind test",
    "Step 10: Compare with the answer key",
]
LAST = len(STEPS) - 1

for k, v in {"step": 0, "done": set(), "data": None, "data_name": None, "pred": None, "result": None}.items():
    st.session_state.setdefault(k, v)
S = st.session_state


# ------------------------------------------------------------------ cached work (same seeds as the notebook)
@st.cache_resource(show_spinner=False)
def get_s1():
    return p.step1_load()


@st.cache_resource(show_spinner=False)
def get_clean():
    return p.step2_clean(get_s1()["df_raw"])


@st.cache_resource(show_spinner=False)
def get_audit():
    return p.step3_audit(get_clean()[0])


@st.cache_resource(show_spinner=False)
def get_train():
    return p.step4_train(get_clean()[0])


@st.cache_resource(show_spinner=False)
def get_charts():
    return p.step5_charts(get_train())


@st.cache_resource(show_spinner=False)
def get_shap():
    return p.step6_shap(get_train())


@st.cache_resource(show_spinner=False)
def get_dashboard():
    return p.step7_dashboard(get_clean()[0])


def rf():
    return get_train()["results"][p.RF_NAME]["pipe"]


def wide_button(label, **kw):
    """Full-width button on newer Streamlit; normal width on older versions."""
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:
        return st.button(label, **kw)


def show(fig):
    st.pyplot(fig, clear_figure=False)


def go(i):
    S.step = i


def unlocked(i):
    """A step opens once every step before it has been run (the Welcome screen counts as done)."""
    return all(j in S.done for j in range(1, i))


# ------------------------------------------------------------------ header and sidebar
st.markdown(
    f'<div style="background:{p.NAVY};padding:18px 24px;border-radius:10px;margin-bottom:12px">'
    '<div style="color:white;font-size:1.9rem;font-weight:700;line-height:1.25">Pinnacle IT Resource Matrix: Guided Model Walkthrough and Blind Test</div>'
    '<p style="color:#E2E8F0;margin:4px 0 0 0">MAIC01802 AI for IT Professionals, Assessment 2 &nbsp;|&nbsp; '
    'Hareen Ranga Karunaratna (ID 737219080)</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Steps")
    st.progress(len(S.done) / LAST, text=f"{len(S.done)} of {LAST} steps run")
    for i, name in enumerate(STEPS):
        mark = "✅" if (i in S.done or (i == 0 and S.step > 0)) else ("▶" if i == S.step else ("○" if unlocked(i) else "🔒"))
        wide_button(f"{mark}  {name}", key=f"nav{i}", on_click=go, args=(i,), disabled=not unlocked(i), type="primary" if i == S.step else "secondary")
    st.divider()
    st.subheader("Model card")
    st.markdown("**Primary model:** Random Forest (300 trees, depth 10, min leaf 5, balanced class weights)")
    st.markdown("**Comparison model:** KNN (k = 9, distance weighted)")
    st.markdown("**Training data:** 8,000 of 10,000 synthetic employees (seed 42)")
    if 4 in S.done:
        t = get_train()["results"]
        st.metric("Held-out test accuracy (2,000)", f"{t[p.RF_NAME]['acc']:.2%}")
        st.metric("Held-out macro ROC-AUC", f"{t[p.RF_NAME]['auc']:.4f}")
    st.caption(f"scikit-learn {sklearn.__version__}. All data is synthetic; no real employee data is used. "
               "Recommendations support, and never replace, a manager's decision.")
    if wide_button("Restart the walkthrough"):
        for k in ("done", "data", "data_name", "pred", "result"):
            S[k] = set() if k == "done" else None
        S.step = 0
        st.rerun()

step = S.step
st.subheader(STEPS[step])


def run_button(i, label, spinner):
    """Shows the Run button for step i; returns True once the step has been run."""
    if i not in S.done:
        if st.button(label, type="primary"):
            with st.spinner(spinner):
                ok = run_step(i)
            if ok:
                S.done.add(i)
                st.rerun()
        return False
    return True


def run_step(i):
    {1: get_s1, 2: get_clean, 3: get_audit, 4: get_train, 5: get_charts, 6: get_shap, 7: get_dashboard,
     8: get_train}[i]()
    return True


def next_button(i):
    if i < LAST:
        st.divider()
        st.button(f"Next: {STEPS[i + 1]} →", type="primary", on_click=go, args=(i + 1,), disabled=i not in S.done)


# ------------------------------------------------------------------ Welcome
if step == 0:
    st.markdown(
        "This app runs the analysis from the assessment **live**, one step at a time, with the same random seeds "
        "as the Colab notebook, then tests the trained model **blind** on a file of employees it has never seen.\n\n"
        "**How it works**\n"
        "1. **Steps 1 to 8** load, cleanse and audit the 10,000 employee training dataset, train the Random Forest "
        "and KNN models, and show the evaluation charts, SHAP explanations, executive dashboard and employee "
        "explanations. Press **Run** on each screen, then **Next**.\n"
        "2. **Step 9** asks you to upload the test file **without** the pathway column. The model predicts a pathway "
        "for every employee.\n"
        "3. **Step 10** asks you to upload the separate **answer key**. The app then compares the predictions with "
        "the answers.\n\n"
        "The test file and answer key (Set B, 2,500 employees, seed 2026) were generated separately from the "
        "training data. The model never sees the answer key until Step 10."
    )
    st.info("All data is synthetic. The pathway labels come from the author's decision rules, with about 7.5% of "
            "labels changed at random on purpose to represent borderline manager judgement.")
    st.divider()
    st.button(f"Start: {STEPS[1]} →", type="primary", on_click=go, args=(1,))

# ------------------------------------------------------------------ Step 1
elif step == 1:
    st.markdown("Loads the raw HR export `pinnacle_raw_it_resource_matrix_10000.csv` (built from four public Kaggle "
                "datasets by `generate_pinnacle_it_matrix_v2.py`, seed 42) and counts the data quality issues.")
    if run_button(1, "Run Step 1", "Loading the raw file..."):
        s1 = get_s1()
        c = st.columns(3)
        c[0].metric("Raw rows", f"{len(s1['df_raw']):,}")
        c[1].metric("Exact duplicate rows", f"{s1['duplicates']:,}")
        c[2].metric("Unique rows", f"{s1['unique']:,}")
        st.markdown("**Data quality issues found**")
        st.dataframe(s1["audit"])
        st.markdown("**Missing cells per column (after deduplication)**")
        st.dataframe(s1["missing"])
        with st.expander("Preview the first 10 raw rows"):
            st.dataframe(s1["df_raw"].head(10))
    next_button(1)

# ------------------------------------------------------------------ Step 2
elif step == 2:
    st.markdown("Six cleansing stages: deduplication, currency scrubbing, text standardisation, ticket repair, "
                "out-of-range quarantine, and missing values imputed later inside the training pipeline "
                "(so no information leaks from the test records).")
    if run_button(2, "Run Step 2", "Cleansing..."):
        df, summary = get_clean()
        st.dataframe(summary, hide_index=True)
        c = st.columns(4)
        c[0].metric("Clean rows", f"{len(df):,}")
        c[1].metric("Roles", df["role_title"].nunique())
        c[2].metric("Job bands", ", ".join(sorted(df["job_band"].unique())))
        c[3].metric("Employment types", ", ".join(sorted(df["employment_type"].unique())))
    next_button(2)

# ------------------------------------------------------------------ Step 3
elif step == 3:
    st.markdown("Checks value ranges, formula consistency, pathway profiles and correlations in the cleansed data.")
    if run_button(3, "Run Step 3", "Auditing..."):
        ranges, checks, prof, fig = get_audit()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**3A. Value ranges of key variables**")
            st.dataframe(ranges)
        with c2:
            st.markdown("**3B. Formula consistency checks**")
            st.dataframe(checks, hide_index=True)
        st.markdown("**3C. Pathway profiles (medians)**")
        st.dataframe(prof.rename(index=p.SHORT))
        st.markdown("**3D. Correlations between key variables**")
        c1, _ = st.columns([2, 1])
        with c1:
            show(fig)
    next_button(3)

# ------------------------------------------------------------------ Step 4
elif step == 4:
    st.markdown("Stratified 80/20 split (8,000 training, 2,000 held-out test records, seed 42). Preprocessing "
                "(median or most frequent imputation, scaling, one-hot encoding) is fitted on the training records "
                "only. Random Forest is the primary model; KNN is the comparison.")
    if run_button(4, "Run Step 4: train both models", "Training the Random Forest and KNN (about 10 seconds)..."):
        t = get_train()
        c = st.columns(2)
        for col, name in zip(c, (p.RF_NAME, p.KNN_NAME)):
            r = t["results"][name]
            with col:
                st.markdown(f"**{name}**")
                m = st.columns(2)
                m[0].metric("Test accuracy", f"{r['acc']:.2%}")
                m[1].metric("Macro ROC-AUC (one vs rest)", f"{r['auc']:.4f}")
                st.dataframe(r["report"].rename(index=p.SHORT))
    next_button(4)

# ------------------------------------------------------------------ Step 5
elif step == 5:
    st.markdown("Confusion matrices, ROC curves and Random Forest feature importance on the 2,000 held-out records.")
    if run_button(5, "Run Step 5", "Drawing the charts..."):
        fig_cm, fig_roc, fig_imp, imp = get_charts()
        st.markdown("**5A. Confusion matrices**")
        show(fig_cm)
        st.markdown("**5B. One vs rest ROC curves**")
        show(fig_roc)
        st.markdown("**5C. Top 10 Random Forest feature importances**")
        c1, c2 = st.columns([2, 1])
        with c1:
            show(fig_imp)
        with c2:
            st.dataframe(imp)
    next_button(5)

# ------------------------------------------------------------------ Step 6
elif step == 6:
    st.markdown("SHAP (SHapley Additive exPlanations) shows how much each feature pushes a prediction towards or "
                "away from each pathway. A random sample of 500 test records keeps the run time short.")
    if run_button(6, "Run Step 6: SHAP", "Calculating SHAP values for 500 records (about 30 to 60 seconds)..."):
        top, fig_bar, fig_bee = get_shap()
        st.markdown("**6A. Mean |SHAP| value by pathway (top 10 features)**")
        st.dataframe(top)
        show(fig_bar)
        st.markdown("**6B. Beeswarm for the highest-risk decision: Pathway 3 (VRS and replace)**")
        c1, _ = st.columns([2, 1])
        with c1:
            show(fig_bee)
    next_button(6)

# ------------------------------------------------------------------ Step 7
elif step == 7:
    st.markdown("Four-panel executive dashboard: pathway mix, four-quadrant placement matrix, 24-month cost "
                "comparison by role, and pathway mix by role.")
    if run_button(7, "Run Step 7", "Building the dashboard..."):
        fig, money = get_dashboard()
        show(fig)
        st.markdown("**Net 24-month financial impact by pathway (NZD)**")
        st.dataframe(money.rename_axis("Pathway"))
    next_button(7)

# ------------------------------------------------------------------ Step 8
elif step == 8:
    st.markdown("Explains why one employee was given a pathway: their place in the four-quadrant matrix, their "
                "measures against the decision rules, and the Random Forest probabilities. The what-if simulator "
                "tests a made-up employee.")
    if run_button(8, "Run Step 8", "Preparing the explainer..."):
        df = get_clean()[0]
        tab1, tab2 = st.tabs(["Explain an employee from the dataset", "What-if simulator"])
        with tab1:
            ids = df["employee_id"].tolist()
            emp = st.selectbox("Employee ID", ids, index=0)
            show(p.explain_by_id(rf(), df, emp))
            plt.close("all")
        with tab2:
            c = st.columns(3)
            role = c[0].selectbox("Role", p.CANON_ROLES, index=p.CANON_ROLES.index("Cloud Solutions Architect"))
            band = c[1].selectbox("Job band", p.CANON_BANDS, index=3)
            exp_gap = c[2].slider("Experience gap (years)", 0.0, 10.0, 2.0, 0.5)
            c = st.columns(5)
            kpi = c[0].slider("Last-year KPI (1 to 5)", 1.0, 5.0, 4.15, 0.05)
            gap = c[1].slider("Knowledge gap (%)", 0, 100, 28) / 100
            util = c[2].slider("Weekly utilisation (%)", 20, 130, 76) / 100
            sla = c[3].slider("SLA breach rate (%)", 0, 60, 9) / 100
            csat = c[4].slider("CSAT score", 0.0, 100.0, 81.0, 1.0)
            show(p.simulate(rf(), "SIM-01", role, band, exp_gap, gap, kpi, sla, util, csat))
            plt.close("all")
    next_button(8)

# ------------------------------------------------------------------ Step 9
elif step == 9:
    st.markdown("Upload the test file **without** the pathway column, for example "
                "`validation_set_B_2500_unlabelled.csv`. The model trained in Step 4 predicts a pathway for every "
                "employee. Nothing is retrained.")
    c1, c2 = st.columns([2, 1])
    with c1:
        up = st.file_uploader("Unlabelled test file (CSV)", type="csv", key="up_data")
    with c2:
        st.write("")
        st.write("")
        use_b = st.button("Use Set B from this repository")
    if up is not None and S.data_name != up.name:
        S.data, S.data_name, S.pred, S.result = pd.read_csv(up), up.name, None, None
        S.done.discard(9); S.done.discard(10)
    elif use_b:
        S.data = pd.read_csv("test_data/validation_set_B_2500_unlabelled.csv")
        S.data_name, S.pred, S.result = "validation_set_B_2500_unlabelled.csv", None, None
        S.done.discard(9); S.done.discard(10)

    if S.data is not None:
        data = p.standardise(S.data)
        missing, answers = p.check_input(data)
        st.markdown(f"**Data check: {S.data_name}**")
        k = st.columns(4)
        k[0].metric("Employees", f"{len(data):,}")
        k[1].metric("Columns", S.data.shape[1])
        k[2].metric("Missing cells in model inputs", "n/a" if missing else int(data[p.FEATURES].isna().sum().sum()))
        k[3].metric("Answer column in file", "Yes" if answers else "No")
        if missing:
            st.error("These required columns are missing: " + ", ".join(missing))
        else:
            if answers:
                st.warning("This file contains the answer column(s) " + ", ".join(answers) +
                           ". They are removed before prediction, so the model cannot see them.")
                data = data.drop(columns=answers)
            else:
                st.success("All 17 model input columns found and no answer column is present. The test is blind.")
            with st.expander("Preview the first 10 rows"):
                st.dataframe(S.data.head(10))
            if S.pred is None and st.button("Run blind prediction", type="primary"):
                with st.spinner("Predicting pathways..."):
                    S.pred = p.blind_predict(get_train()["results"], data)
                    S.done.add(9)
                st.rerun()

    if S.pred is not None:
        pred = S.pred[0]
        st.markdown("**Predicted pathways (Random Forest)**")
        counts = pred["predicted_pathway"].map(p.SHORT).value_counts().reindex(list(p.SHORT.values())).fillna(0).astype(int)
        m = st.columns(4)
        for col, (name, n) in zip(m, counts.items()):
            col.metric(name, f"{n:,}", f"{n / len(pred):.1%} of employees", delta_color="off")
        fig, ax = plt.subplots(figsize=(8, 2.8))
        names = list(counts.index[::-1])
        ax.barh(names, counts.values[::-1], color=[p.PALETTE[k] for k in list(p.SHORT)[::-1]])
        ax.set_xlabel("Employees")
        ax.set_title("Predicted pathway distribution", fontweight="bold", color=p.NAVY)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        c1, _ = st.columns([2, 1])
        with c1:
            show(fig)
        plt.close(fig)
        st.dataframe(pred, height=260)
        st.download_button("Download predictions (CSV)", pred.to_csv(index=False), "model_predictions.csv", "text/csv")
    next_button(9)

# ------------------------------------------------------------------ Step 10
elif step == 10:
    st.markdown("Upload the separate answer key, for example `validation_set_B_2500_answer_key.csv`. The app matches "
                "it to the predictions by employee ID and compares them.")
    key_up = st.file_uploader("Answer key (CSV)", type="csv", key="up_key")
    if key_up is not None:
        key = pd.read_csv(key_up)
        if "employee_id" not in key or p.TARGET not in key:
            st.error(f"The answer key needs the columns employee_id and {p.TARGET}.")
        else:
            S.result = p.score(S.pred[0], S.pred[1], key)
            S.done.add(10)

    res = S.result
    if res is not None:
        if res["matched"] < len(S.pred[0]):
            st.warning(f"Only {res['matched']:,} of {len(S.pred[0]):,} employees were found in the answer key.")
        a = st.columns(3)
        a[0].metric("Random Forest accuracy vs answer key", f"{res['accuracy']:.2%}",
                    f"{res['matched']:,} employees matched", delta_color="off")
        if "rule_accuracy" in res:
            a[1].metric("Accuracy vs rule decisions", f"{res['rule_accuracy']:.2%}", "before the 7.5% label noise",
                        delta_color="off")
            a[2].metric("Highest possible accuracy", f"{res['ceiling']:.2%}", "labels unchanged by noise",
                        delta_color="off")
        st.markdown("**Both models on the blind test file**")
        st.dataframe(res["table"], hide_index=True)
        st.caption("About 7.5% of answer key labels were changed at random on purpose to represent borderline manager "
                   "judgement. No model can predict these, which sets the highest possible accuracy. Because the "
                   "labels come from the author's own rules, this test shows the model learned those rules; it is "
                   "not evidence of accuracy on real employees.")
        c1, c2 = st.columns([1.1, 1])
        with c1:
            fig = p.blind_cm_figure(res, S.data_name.split("_2500")[0].replace("validation_set_", "Set ")
                                    if S.data_name else "test file")
            show(fig)
            plt.close(fig)
        with c2:
            st.markdown("**Random Forest precision, recall and F1 by pathway**")
            st.dataframe(res["report"].rename(index=p.SHORT))
        st.download_button("Download predictions with answers (CSV)", res["merged"].to_csv(index=False),
                           "predictions_vs_answer_key.csv", "text/csv")

        with st.expander("Explain one employee from the test file"):
            m = res["merged"]
            emp = st.selectbox("Employee ID", m["employee_id"].tolist())
            row = m.loc[m["employee_id"] == emp].iloc[0]
            ok = row["predicted_pathway"] == row[p.TARGET]
            st.markdown(f"**Model:** {row['predicted_pathway']} ({row['confidence_pct']:.1f}% confidence)")
            (st.success if ok else st.warning)(f"Answer key: {row[p.TARGET]}")
            d = p.standardise(S.data)
            r = d.loc[d["employee_id"] == emp].iloc[0]
            f = p.transparency_card(emp, r["role_title"], r["job_band"],
                                    r["last_year_kpi_rating"] if pd.notna(r["last_year_kpi_rating"]) else 3.5,
                                    r["knowledge_gap_pct"] if pd.notna(r["knowledge_gap_pct"]) else 0.3,
                                    r["weekly_utilization_pct"] if pd.notna(r["weekly_utilization_pct"]) else 0.8,
                                    r["sla_breach_rate_pct"], row["predicted_pathway"],
                                    [row[f"prob_{p.SHORT[c]}"] / 100 for c in rf().classes_], rf().classes_)
            show(f)
            plt.close(f)
        st.success("Walkthrough complete. A manager reviews every recommendation, and the employee has a right of appeal.")
    elif S.pred is None:
        st.info("Run the blind prediction in Step 9 first.")
