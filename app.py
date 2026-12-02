"""app.py - Streamlit dashboard for
"PWD Welfare Risk Profiling and Assistance Prioritization Using Clustering and
Classification with an Interactive Decision Support Dashboard in Rosario, Agusan del Sur".

Run:  streamlit run app.py
Modules 1-6 = Figures 1-6 of the proposal.  Module 7 (What-If Planner) is the unique feature.
All data are SYNTHETIC unless an LGU extract is uploaded. Output is a screening aid.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import common as C
import rules as R

st.set_page_config(page_title="PWD Welfare Risk Dashboard - Rosario", layout="wide")

TARGETS = {
    "Provisional: moderate or severe difficulty, no assistance in 12 months": "provisional",
    "Sensitivity (stricter): severe, or moderate with a device or caregiver gap": "sensitivity"}
STATUS = ["Pending", "Reviewed by 1 staff member", "Reviewed by 2 or more staff"]


# ----------------------------------------------------------------- caching
@st.cache_data(show_spinner=False)
def cached_demo():
    return C.load_dataset()


@st.cache_data(show_spinner=False)
def cached_upload(raw: bytes):
    return C.load_uploaded(io.BytesIO(raw))


@st.cache_resource(show_spinner="Running clustering and classification ...")
def cached_results(_df, data_key, target, k):
    return C.run_pipeline(_df, target, k)


# --------------------------------------------------------------- sidebar 1
st.sidebar.title("PWD Dashboard")
st.sidebar.caption("Rosario, Agusan del Sur")
source = st.sidebar.radio("Data source", ["Synthetic demo data (pwd_rosario.csv)",
                                          "Upload de-identified LGU CSV"], key="source")
df_raw, data_key, is_synth = None, "demo", True
if source.startswith("Upload"):
    up = st.sidebar.file_uploader("CSV with the schema of Section 6.2", type=["csv"], key="upload")
    if up is not None:
        raw_bytes = up.getvalue()
        try:
            df_raw = cached_upload(raw_bytes)
            data_key, is_synth = hashlib.md5(raw_bytes).hexdigest(), False
        except ValueError as exc:
            st.sidebar.error("Upload rejected: " + str(exc))
if df_raw is None:
    df_raw, _src = cached_demo()
    if source.startswith("Upload"):
        st.sidebar.info("Showing the synthetic demo data until a valid file is uploaded.")
st.sidebar.download_button("Download CSV template (synthetic sample rows)",
                           data=C.template_csv_bytes(df_raw), file_name="pwd_template.csv",
                           mime="text/csv", key="dl_template")
k_sel = st.sidebar.slider("Number of need profiles (K)", 2, 8, 4, key="k_sel")

target_label = st.session_state.get("target_label", list(TARGETS)[0])
if target_label not in TARGETS:
    target_label = list(TARGETS)[0]
try:
    res = cached_results(df_raw, data_key, TARGETS[target_label], int(k_sel))
except ValueError as exc:
    st.error("The analysis could not run: " + str(exc))
    st.stop()

# --------------------------------------------------------------- sidebar 2
st.sidebar.divider()
st.sidebar.subheader("Scoring")
models = list(res.models)
model = st.sidebar.selectbox("Scoring model", models,
                             index=models.index("Random Forest") if "Random Forest" in models else 0,
                             key="model")
w_risk = st.sidebar.slider("Weight: predicted risk", 0.0, 1.0, R.DEFAULT_WEIGHTS[0], 0.05, key="w1")
w_prof = st.sidebar.slider("Weight: profile need", 0.0, 1.0, R.DEFAULT_WEIGHTS[1], 0.05, key="w2")
w_over = st.sidebar.slider("Weight: overdue review", 0.0, 1.0, R.DEFAULT_WEIGHTS[2], 0.05, key="w3")
W = R.norm_weights((w_risk, w_prof, w_over))
st.sidebar.caption("Normalised weights: %.2f / %.2f / %.2f" % W)
hi = st.sidebar.slider("High tier cut-off (score >=)", 0.30, 0.90, R.TIER_HIGH, 0.01, key="hi")
med = st.sidebar.slider("Medium tier cut-off (score >=)", 0.10, 0.80, R.TIER_MED, 0.01, key="med")
if med >= hi:
    st.sidebar.warning("Medium cut-off must be below the High cut-off; using High minus 0.05.")
    med = max(0.05, hi - 0.05)
scored = C.apply_priority(res, model, W, hi, med)

st.sidebar.divider()
staff = st.sidebar.checkbox("Authorized LGU staff view (show pseudonymous ID and purok)",
                            value=is_synth, key="staff")
mask_small = st.sidebar.checkbox("Mask counts under 5 in tables", value=True, key="mask")

st.sidebar.divider()
st.sidebar.subheader("Filters (Modules 3 to 6)")
st.sidebar.caption("Leave a list empty to include everything.")
y0, y1 = int(min(res.years)), int(max(res.years))
yr = st.sidebar.slider("Registration year", y0, y1, (y0, y1), key="yr") if y0 < y1 else (y0, y1)


def pick(label, col, order=None):
    opts = order if order else sorted(scored[col].astype(str).unique())
    return st.sidebar.multiselect(label, opts, default=[], key="f_" + col)


f_brgy = pick("Barangay", "barangay")
f_age = pick("Age group", "age_group", C.AGE_GROUPS)
f_dis = pick("Disability type", "disability_type")
f_sev = pick("Severity", "severity_level", ["Mild", "Moderate", "Severe"])
f_tier = pick("Priority tier", "tier", R.TIERS)
f_clu = pick("Need profile", "cluster_name")
m = scored["reg_year"].between(yr[0], yr[1])
for col, sel in [("barangay", f_brgy), ("age_group", f_age), ("disability_type", f_dis),
                 ("severity_level", f_sev), ("tier", f_tier), ("cluster_name", f_clu)]:
    if sel:
        m &= scored[col].astype(str).isin(sel)
f = scored[m].copy()


# ----------------------------------------------------------------- helpers
def hide_ids(d):
    return d if staff else d.drop(columns=[c for c in ("pseudo_id", "purok") if c in d.columns])


def show(d, count_cols=None):
    d = hide_ids(d)
    if mask_small and count_cols:
        d = C.suppress_counts(d, [c for c in count_cols if c in d.columns])
    st.dataframe(d, hide_index=True)


def chart(fig, key):
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig, key=key)


def bar_counts(s, order, title):
    vc = s.value_counts()
    cats = [o for o in order if o in vc.index] + [x for x in vc.index if x not in order]
    fig = px.bar(x=[str(c) for c in cats], y=[int(vc[c]) for c in cats],
                 labels={"x": "", "y": "PWDs"}, title=title)
    return fig


def heat(z, xs, ys, text, title, scale="Blues"):
    fig = go.Figure(go.Heatmap(z=z, x=xs, y=ys, text=text, texttemplate="%{text}",
                               colorscale=scale, hoverongaps=False))
    fig.update_layout(title=title)
    fig.update_yaxes(autorange="reversed")
    return fig


def fmt_ci(v, lo, hi_):
    return "%.2f (%.2f to %.2f)" % (v, lo, hi_)


st.title("PWD Welfare Risk Profiling and Assistance Prioritization")
st.caption("Interactive decision support dashboard - Rosario, Agusan del Sur - Agusan del Sur State University, Capstone Project 1")
if is_synth:
    st.warning("SYNTHETIC DEMONSTRATION DATA. Every record is made up by generate_data.py. "
               "Values are illustrative and are not study findings.")
st.info("Screening aid only. It does not decide eligibility and does not replace assessment by "
        "social workers and health professionals.")

tabs = st.tabs(["1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
                "4 Interpretation and Insights", "5 Decision Support", "6 Reporting",
                "7 What-If Planner (unique)"])

# ======================================================= MODULE 1 (Figure 1)
with tabs[0]:
    d = res.df
    st.header("Module 1 - Data Exploration")
    c = st.columns(5)
    c[0].metric("Records", len(d))
    c[1].metric("Registration years", "%d-%d" % (min(res.years), max(res.years)))
    c[2].metric("Barangays", d["barangay"].nunique())
    c[3].metric("Severe (%)", "%.1f" % (100 * (d["severity_level"] == "Severe").mean()))
    c[4].metric("No PWD ID (%)", "%.1f" % (100 * (d["pwd_id_status"] == "No ID").mean()))

    g = d.groupby(["reg_year", "barangay"]).size().reset_index(name="PWDs")
    a, b = st.columns(2)
    with a:
        fig = px.bar(g, x="reg_year", y="PWDs", color="barangay", title="Records by registration year")
        fig.update_xaxes(type="category")
        chart(fig, "m1_year")
    with b:
        pv = d.pivot_table(index="barangay", columns="reg_year", values="pseudo_id",
                           aggfunc="count", fill_value=0)
        txt = [["<5" if 0 < v < C.SMALL_N else str(int(v)) for v in row] for row in pv.values]
        chart(heat(pv.values, [str(x) for x in pv.columns], list(pv.index), txt,
                   "Records by barangay and year (counts under 5 shown as <5)"), "m1_heat")
    g2 = d.groupby(["disability_type", "severity_level"]).size().reset_index(name="PWDs")
    chart(px.bar(g2, x="disability_type", y="PWDs", color="severity_level",
                 category_orders={"severity_level": ["Mild", "Moderate", "Severe"]},
                 title="Records by disability type and severity"), "m1_dis")

    st.subheader("Distributions")
    r1 = st.columns(3)
    with r1[0]:
        chart(px.histogram(d, x="age", nbins=20, title="Age"), "m1_age")
    with r1[1]:
        chart(bar_counts(d["hh_income_band"].fillna("Missing"), list(R.INCOME_ORD) + ["Missing"],
                         "Income band"), "m1_inc")
    with r1[2]:
        chart(bar_counts(d["employment_status"], R.EMP_CATS, "Employment status"), "m1_emp")
    r2 = st.columns(3)
    with r2[0]:
        chart(bar_counts(d["education_level"], list(R.EDU_ORD), "Education level"), "m1_edu")
    with r2[1]:
        chart(bar_counts(d["travel_time_cat"], R.TRAVEL_CATS, "Travel time to municipal center"), "m1_trv")
    with r2[2]:
        cg = pd.to_numeric(d["caregiver_available"]).map({1: "Caregiver available", 0: "No caregiver"})
        chart(bar_counts(cg, ["Caregiver available", "No caregiver"], "Caregiver availability"), "m1_cg")

    st.subheader("Completeness table")
    st.caption("'None' and 'Not applicable' are valid categories and are kept, not treated as missing.")
    show(C.completeness_table(d))
    st.subheader("Internal consistency checks")
    show(C.consistency_checks(d))

    st.subheader("High-priority label audit")
    st.write("Active definition: **%s**" % target_label)
    ycol = "target_sensitivity" if res.target == "sensitivity" else "target_provisional"
    a, b = st.columns(2)
    with a:
        yy = d.assign(split=np.where(res.train, "Training years", "Hold-out years")) \
            .groupby(["reg_year", "split"])[ycol].agg(["sum", "size"]).reset_index()
        yy["High-priority share"] = yy["sum"] / yy["size"]
        fig = px.bar(yy, x="reg_year", y="High-priority share", color="split",
                     title="Share labelled high priority, by year")
        fig.update_xaxes(type="category")
        chart(fig, "m1_label")
    with b:
        st.write("Label reconciliation (provisional vs sensitivity definition)")
        show(C.label_reconciliation(d), ["Records"])
        st.write("Cases: training years **%d** of %d; hold-out years **%d** of %d."
                 % (res.y[res.train].sum(), res.train.sum(), res.y[res.hold].sum(), res.hold.sum()))
    if res.epv >= 10:
        st.success("%d high-priority cases in the training years = %.1f per predictor (rule of thumb: 10 or more)."
                   % (res.n_pos_train, res.epv))
    else:
        st.warning("Only %.1f high-priority cases per predictor in the training years; interpret models with care."
                   % res.epv)

# ======================================================= MODULE 2 (Figure 2)
with tabs[1]:
    st.header("Module 2 - Data Mining Analysis")
    st.radio("Target label (applies to the whole dashboard)", list(TARGETS), key="target_label",
             help="The LGU gives the final written definition (Annex A5). Both are run in parallel.")

    kt = res.k_table
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Elbow (inertia)", "Silhouette", "Davies-Bouldin"))
    for i, col in enumerate(["inertia", "silhouette", "davies_bouldin"], start=1):
        fig.add_trace(go.Scatter(x=kt["k"], y=kt[col], mode="lines+markers", showlegend=False), row=1, col=i)
        fig.add_vline(x=res.k, line_dash="dot", row=1, col=i)
    fig.add_hline(y=R.SILHOUETTE_MIN, line_dash="dash", line_color="red", row=1, col=2)
    fig.update_layout(height=320)
    chart(fig, "m2_k")
    sil = float(kt.loc[kt["k"] == res.k, "silhouette"].iloc[0])
    dbi = float(kt.loc[kt["k"] == res.k, "davies_bouldin"].iloc[0])
    c = st.columns(4)
    c[0].metric("Selected K", res.k)
    c[1].metric("Silhouette", "%.3f" % sil, "meets 0.25 minimum" if sil >= R.SILHOUETTE_MIN else "below 0.25 - reported, not hidden",
              delta_color="off")
    c[2].metric("Davies-Bouldin", "%.3f" % dbi)
    c[3].metric("Stability across random starts (ARI)", "%.2f" % res.stability)
    st.caption("Highest silhouette between K=3 and K=6 is K=%d. Profile A has the highest observed high-priority rate." % res.rec_k)

    st.subheader("Cluster profile table")
    show(res.profiles, ["Records"])

    st.subheader("Model comparison on the later (hold-out) years")
    mt = res.metrics
    disp = pd.DataFrame({
        "Model": mt["Model"], "Threshold": mt["Threshold"].round(2),
        "CV recall (training)": mt["CV recall (training)"].round(3),
        "Recall (95% CI)": [fmt_ci(a_, b_, c_) for a_, b_, c_ in zip(mt["Recall"], mt["Recall low"], mt["Recall high"])],
        "Precision": mt["Precision"].round(3), "F1": mt["F1"].round(3),
        "PR-AUC (95% CI)": [fmt_ci(a_, b_, c_) for a_, b_, c_ in zip(mt["PR-AUC"], mt["PR-AUC low"], mt["PR-AUC high"])],
        "ROC-AUC": mt["ROC-AUC"].round(3),
        "Recall change vs Logistic Regression": mt["Recall change vs Logistic Regression"].round(3)})
    st.dataframe(disp, hide_index=True)
    for note in res.dropped:
        st.warning("Dropped: " + note)
    st.caption("Threshold is tuned inside the cross-validation folds (highest F1 among thresholds that reach recall >= %.2f), never on the hold-out." % R.RECALL_TARGET)

    mrow = mt[mt["Model"] == model].iloc[0]
    a, b = st.columns(2)
    with a:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=float(mrow["Recall"]), number={"valueformat": ".2f"},
            title={"text": "Hold-out recall, high-priority class (%s)" % model},
            gauge={"axis": {"range": [0, 1]}, "bar": {"color": "#2e86c1"},
                   "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75,
                                 "value": R.RECALL_TARGET}}))
        gauge.update_layout(height=300)
        chart(gauge, "m2_gauge")
        st.caption("Red line = target recall of %.2f." % R.RECALL_TARGET)
    with b:
        cm = res.cms[model]
        chart(heat(cm, ["Predicted not high", "Predicted high"], ["Actual not high", "Actual high"],
                   cm.astype(int).astype(str), "Confusion matrix, hold-out (%s)" % model), "m2_cm")

    st.subheader("Feature importance (permutation, hold-out PR-AUC drop)")
    imp = res.importance[model]
    fig = px.bar(imp, x="importance", y="predictor", orientation="h", error_x="sd")
    fig.update_yaxes(autorange="reversed")
    chart(fig, "m2_imp")

    a, b = st.columns(2)
    with a:
        st.subheader("Leakage guard")
        if res.leaked:
            st.error("Leaky fields found in the model: " + ", ".join(res.leaked))
        else:
            st.success("PASS: no outcome, snapshot, area or identifier field is used as a predictor. "
                       "Predictors: " + ", ".join(R.PREDICTORS))
        st.dataframe(C.leakage_table(res.cols)[0], hide_index=True)
    with b:
        st.subheader("Fairness audit (hold-out recall)")
        ft = C.fairness_table(res, model)
        st.dataframe(ft.round(3), hide_index=True)
        ok = ft.dropna(subset=["Recall"])
        if len(ok):
            fig = px.bar(ok, x="Group", y="Recall", color="Attribute")
            fig.add_hline(y=float(mrow["Recall"]), line_dash="dash")
            chart(fig, "m2_fair")
            low = ok[ok["Recall"] < float(mrow["Recall"]) - 0.10]
            if len(low):
                st.warning("Groups missed more often than average: " + ", ".join(low["Group"]))

    st.subheader("Staff label and review status per profile")
    st.caption("At least two LGU staff review every profile for recognizability (Objective 2).")
    with st.expander("Edit labels and status", expanded=False):
        for i in range(res.k):
            c = st.columns([2, 3, 3])
            c[0].write("**%s**" % res.cluster_names[i])
            c[1].text_input("Staff label", key="lbl_%d" % i, placeholder="e.g. Isolated, severe, no caregiver")
            c[2].selectbox("Review status", STATUS, key="rev_%d" % i)

# ======================================================= MODULE 3 (Figure 3)
with tabs[2]:
    st.header("Module 3 - Interactive Visualization")
    st.caption("All charts respond to the sidebar filters. %d of %d PWDs match." % (len(f), len(scored)))
    if f.empty:
        st.warning("No PWDs match the filters.")
    else:
        a, b = st.columns(2)
        with a:
            g = f.groupby(["barangay", "tier"]).size().reset_index(name="PWDs")
            chart(px.bar(g, x="PWDs", y="barangay", color="tier", orientation="h",
                         color_discrete_map=R.TIER_COLORS, category_orders={"tier": R.TIERS},
                         title="Priority tiers by barangay"), "m3_tier")
        with b:
            g = f.groupby(["cluster_name", "severity_level"]).size().reset_index(name="PWDs")
            chart(px.sunburst(g, path=["cluster_name", "severity_level"], values="PWDs",
                              title="Need profile and severity"), "m3_sun")
        a, b = st.columns(2)
        with a:
            fig = px.scatter(f, x="age", y="priority_score", color="tier", opacity=0.7,
                             color_discrete_map=R.TIER_COLORS, category_orders={"tier": R.TIERS},
                             hover_data=["pseudo_id" if staff else "barangay"],
                             title="Age and priority score")
            chart(fig, "m3_sc")
        with b:
            ar = C.area_summary(f)
            ar.loc[ar["PWDs"] < C.SMALL_N, "% High"] = np.nan
            fig = px.bar(ar, x="barangay", y="% High", hover_data=["PWDs"],
                         title="Barangay comparison: % High tier (groups under 5 hidden)")
            chart(fig, "m3_cmp")
        st.subheader("Barangay drill-down")
        sel = st.selectbox("Barangay", sorted(f["barangay"].unique()), key="drill")
        sub = f[f["barangay"] == sel].sort_values("rank")
        c = st.columns(4)
        c[0].metric("PWDs", len(sub))
        c[1].metric("High tier", int((sub["tier"] == "High").sum()))
        c[2].metric("Average score", "%.2f" % sub["priority_score"].mean())
        c[3].metric("Overdue for review", int((sub["overdue_review_flag"] == 1).sum()))
        if staff:
            show(sub[["rank", "pseudo_id", "purok", "age_group", "severity_level", "cluster_name",
                      "tier", "priority_score", "suggested_action"]].round({"priority_score": 3}).head(200))
        else:
            st.info("The pseudonymous list is shown only in the authorized staff view (sidebar).")

# ======================================================= MODULE 4 (Figure 4)
with tabs[3]:
    st.header("Module 4 - Interpretation and Insights")
    st.warning("SCREENING AID, NOT A DETERMINATION OF ELIGIBILITY. Profiles describe patterns of "
               "circumstances, not people. A social worker reviews every flagged person.")
    st.subheader("Plain-language profile cards")
    cols = st.columns(2)
    for i in range(res.k):
        row = res.profiles.iloc[i]
        mix = scored[scored["cluster_id"] == i]["tier"].value_counts()
        with cols[i % 2]:
            with st.container(border=True):
                label = st.session_state.get("lbl_%d" % i, "")
                st.subheader(res.cluster_names[i] + (" - " + label if label else ""))
                st.write("**%d PWDs** (%.1f%% of the register). Observed high-priority rate in training years: **%.0f%%**."
                         % (row["Records"], row["Share of PWDs (%)"], 100 * res.cluster_rate[i]))
                st.write("In plain words: people in this group are typically " + ", ".join(res.cluster_traits[i]) + ".")
                st.write("Candidate actions for the LGU to evaluate:")
                for act in res.cluster_actions[i]:
                    st.write("- " + act)
                st.caption("Current tiers: High %d, Medium %d, Low %d. Review status: %s."
                           % (mix.get("High", 0), mix.get("Medium", 0), mix.get("Low", 0),
                              st.session_state.get("rev_%d" % i, STATUS[0])))
    st.subheader("Notes on model limits")
    mr = res.metrics[res.metrics["Model"] == model].iloc[0]
    top3 = ", ".join(res.importance[model]["predictor"].head(3))
    st.write("- Hold-out recall for %s is %s; precision is %.2f, so some flagged PWDs will not have an unmet need."
             % (model, fmt_ci(mr["Recall"], mr["Recall low"], mr["Recall high"]), mr["Precision"]))
    st.write("- Factors most associated with the high-priority label in this run: %s." % top3)
    st.write("- Clusters and models use the same registration-time variables, so agreement between them is partly built in.")
    st.write("- Only registered PWDs are covered; unregistered PWDs are invisible to these models.")
    st.write("- Results describe Rosario only and are associations, not causes.")
    if is_synth:
        st.write("- These numbers come from synthetic data and are illustrative, not findings.")

# ======================================================= MODULE 5 (Figure 5)
with tabs[4]:
    st.header("Module 5 - Decision Support")
    if f.empty:
        st.warning("No PWDs match the filters.")
    else:
        st.subheader("Prioritized action table")
        c = st.columns([2, 1])
        tiers_show = c[0].multiselect("Tiers to show", R.TIERS, default=["High"], key="m5_tiers")
        nrow = c[1].slider("Rows", 10, 200, 50, key="m5_rows")
        t = f[f["tier"].isin(tiers_show or R.TIERS)].sort_values("rank").head(nrow)
        t = t.assign(**{"days to review due (negative = overdue)": t["days_to_review_due"]})
        show(t[["rank", "pseudo_id", "barangay", "age_group", "severity_level", "cluster_name", "tier",
                "priority_score", "suggested_action", "days to review due (negative = overdue)"]]
             .round({"priority_score": 3}))

        a, b = st.columns(2)
        with a:
            st.subheader("Area summary for staff time and budget")
            show(C.area_summary(f), ["PWDs", "High", "Medium", "Low"])
        with b:
            st.subheader("Flag counts by score threshold")
            tc = C.threshold_counts(f)
            chart(px.bar(tc, x="Score threshold", y="PWDs flagged", title="PWDs flagged at each threshold"), "m5_thr")

        st.subheader("Capacity planner and weekly visit calendar")
        c = st.columns(4)
        vpd = c[0].number_input("Visits per day", 1, 30, 4, key="m5_vpd")
        dpw = c[1].number_input("Visit days per week", 1, 5, 5, key="m5_dpw")
        wks = c[2].number_input("Weeks to plan", 1, 12, 4, key="m5_wks")
        sch_t = c[3].multiselect("Tiers to schedule", R.TIERS, default=["High"], key="m5_sch")
        cal, left, need_wk = C.visit_schedule(f, int(vpd), int(dpw), int(wks), tuple(sch_t or ["High"]))
        c = st.columns(4)
        c[0].metric("PWDs to schedule", int(len(f[f["tier"].isin(sch_t or ["High"])])))
        c[1].metric("Scheduled in plan", int(cal["Visits"].sum()) if len(cal) else 0)
        c[2].metric("Not yet scheduled", left)
        c[3].metric("Weeks needed at this capacity", need_wk)
        if len(cal):
            wk_n = int(cal["Week"].max())
            z = np.zeros((wk_n, int(dpw)))
            tx = [[""] * int(dpw) for _ in range(wk_n)]
            for r_ in cal.itertuples(index=False):
                z[int(r_.Week) - 1, int(r_.Day)] += r_.Visits
                cur = tx[int(r_.Week) - 1][int(r_.Day)]
                tx[int(r_.Week) - 1][int(r_.Day)] = (cur + "<br>" if cur else "") + "%s (%d)" % (r_.Barangay, r_.Visits)
            days = ["Mon", "Tue", "Wed", "Thu", "Fri"][:int(dpw)]
            chart(heat(z, days, ["Week %d" % (i + 1) for i in range(wk_n)], tx, "Weekly visit calendar (visits per day)", "Greens"), "m5_cal")
            show(cal[["Date", "Weekday", "Barangay", "Visits", "Main_action", "IDs"]]
                 .rename(columns={"Main_action": "Main action", "IDs": "pseudo_id"}))

        st.subheader("Risk heat grid: % High tier by barangay and need profile")
        n_ = f.pivot_table(index="barangay", columns="cluster_name", values="pseudo_id", aggfunc="count", fill_value=0)
        h_ = f.assign(_h=(f["tier"] == "High").astype(int)).pivot_table(
            index="barangay", columns="cluster_name", values="_h", aggfunc="sum", fill_value=0)
        pct = (100 * h_ / n_.replace(0, np.nan)).where(n_ >= C.SMALL_N)
        txt = [["" if pd.isna(v) else "%.0f%%" % v for v in row] for row in pct.values]
        chart(heat(pct.values, list(pct.columns), list(pct.index), txt, "Cells with fewer than 5 PWDs are blank", "Reds"), "m5_heat")

        st.subheader("Days since last service countdown")
        hh = f[(f["tier"] == "High")].dropna(subset=["days_to_review_due"])
        if len(hh):
            fig = px.histogram(hh, x="days_to_review_due", nbins=24,
                               title="High-tier PWDs: days until the %d-month review is due (left of 0 = overdue)" % R.OVERDUE_MONTHS)
            fig.add_vline(x=0, line_dash="dash", line_color="red")
            chart(fig, "m5_cd")
            st.metric("High-tier PWDs overdue for review", int((hh["days_to_review_due"] < 0).sum()))

# ======================================================= MODULE 6 (Figure 6)
with tabs[5]:
    st.header("Module 6 - Reporting")
    if f.empty:
        st.warning("No PWDs match the filters.")
    else:
        c = st.columns(3)
        with c[0]:
            st.subheader("PDF summary")
            st.caption("For the Municipal Mayor and the MSWDO (whole register; counts under 5 are shown as <5).")
            st.download_button("Download PDF summary",
                               data=C.make_summary_pdf(res, scored, model, W, hi, med, is_synth),
                               file_name="pwd_municipal_summary.pdf", mime="application/pdf", key="dl_pdf")
        with c[1]:
            st.subheader("CSV priority list")
            st.caption("Follows the sidebar filters. No purok and no exact age; rare disability types are suppressed.")
            st.download_button("Download CSV priority list", data=C.priority_csv(f),
                               file_name="pwd_priority_list.csv", mime="text/csv", key="dl_csv")
        with c[2]:
            st.subheader("Area summary CSV")
            ar = C.suppress_counts(C.area_summary(f), ["PWDs", "High", "Medium", "Low"])
            st.download_button("Download area summary", data=ar.to_csv(index=False).encode("utf-8"),
                               file_name="pwd_area_summary.csv", mime="text/csv", key="dl_area")
        st.subheader("Preview of the CSV priority list")
        st.dataframe(pd.read_csv(io.BytesIO(C.priority_csv(f))).head(15), hide_index=True)
        st.subheader("Printable barangay follow-up list")
        if staff:
            fb = st.selectbox("Barangay", sorted(scored["barangay"].unique()), key="m6_brgy")
            st.caption("Prepared by LGU staff from the pseudonymous IDs. A social worker reviews every listed person.")
            st.download_button("Download follow-up list (PDF)", data=C.make_followup_pdf(scored, fb, is_synth),
                               file_name="followup_%s.pdf" % fb.replace(" ", "_"), mime="application/pdf", key="dl_follow")
        else:
            st.info("Follow-up lists are available only in the authorized staff view (sidebar).")

# ============================================ MODULE 7 - UNIQUE FEATURE
with tabs[6]:
    st.header("Module 7 - What-If Planner (unique feature)")
    st.write("Two tools no register or count table gives the LGU: **Why this tier?** explains one PWD's score, "
             "and the **Intervention Simulator** shows how many unmet-need cases a budget could avoid, "
             "and which action buys the most per peso.")
    st.caption("Estimates reuse the fitted model, so they show associations in the register, not proven causal effects. "
               "Unit costs are placeholder assumptions: replace them with MSWDO figures.")

    st.subheader("A. Why this tier?")
    if staff:
        ids = list(scored.sort_values("rank")["pseudo_id"].head(300))
        pid = st.selectbox("Pseudonymous ID (top 300 by rank)", ids, key="m7_pid")
        out = C.explain_person(res, scored, pid, model, W)
        if out is not None:
            row, comp, drv = out
            c = st.columns(4)
            c[0].metric("Priority score", "%.2f" % row["priority_score"])
            c[1].metric("Tier", row["tier"])
            c[2].metric("Need profile", row["cluster_name"])
            c[3].metric("Suggested action", row["suggested_action"])
            a, b = st.columns(2)
            with a:
                fig = px.bar(comp, x="Contribution", y="Component", orientation="h", title="Score components")
                fig.update_yaxes(autorange="reversed")
                chart(fig, "m7_comp")
            with b:
                fig = px.bar(drv, x="Effect on risk", y="Factor", orientation="h",
                             title="Top factors (Logistic Regression: + raises, - lowers risk)")
                fig.update_yaxes(autorange="reversed")
                chart(fig, "m7_drv")
    else:
        st.info("Tick 'Authorized LGU staff view' in the sidebar to explain individual PWDs.")

    st.subheader("B. Intervention simulator")
    cc = st.columns(4)
    plan = {R.DEVICE: cc[0].slider("Assistive devices", 0, 200, 30, key="m7_dev"),
            R.CAREGIVER: cc[1].slider("Caregiver support", 0, 200, 20, key="m7_cg"),
            R.OUTREACH: cc[2].slider("Outreach / mobile assessment", 0, 200, 30, key="m7_out"),
            R.REVIEW: cc[3].slider("Overdue review catch-up", 0, 200, 30, key="m7_rev")}
    with st.expander("Unit cost per PWD (PHP) - assumptions"):
        cs = st.columns(4)
        costs = {nm: cs[i].number_input(nm, 0, 1000000, int(R.DEFAULT_COSTS[nm]), 500, key="cost_%d" % i)
                 for i, nm in enumerate(R.INTERVENTIONS)}
    after, tbl = C.simulate_plan(res, scored, model, plan, costs, W, hi, med)
    show(tbl)
    st.caption("Review catch-up only clears the overdue flag; it does not change welfare risk, so it avoids no cases.")
    bc, ac = scored["tier"].value_counts(), after["tier"].value_counts()
    tt = pd.DataFrame({"tier": R.TIERS * 2, "PWDs": [int(bc.get(x, 0)) for x in R.TIERS] + [int(ac.get(x, 0)) for x in R.TIERS],
                       "when": ["Before"] * 3 + ["After"] * 3})
    a, b = st.columns(2)
    with a:
        chart(px.bar(tt, x="tier", y="PWDs", color="when", barmode="group", title="Tier counts before and after"), "m7_tiers")
    with b:
        hb = scored[scored["tier"] == "High"].groupby("barangay").size()
        ha = after[after["tier"] == "High"].groupby("barangay").size()
        bb = pd.DataFrame({"Before": hb, "After": ha}).fillna(0).reset_index()
        bb = bb.melt(id_vars="barangay", var_name="when", value_name="High-tier PWDs")
        chart(px.bar(bb, x="barangay", y="High-tier PWDs", color="when", barmode="group",
                     title="High tier by barangay"), "m7_brgy")
    c = st.columns(3)
    c[0].metric("Total cost (PHP)", "{:,.0f}".format(float(tbl["Cost (PHP)"].sum()) if len(tbl) else 0))
    c[1].metric("Expected cases avoided", "%.1f" % (float(scored["risk_prob"].sum() - after["risk_prob"].sum())))
    c[2].metric("High tier: before to after", "%d to %d" % (int((scored["tier"] == "High").sum()), int((after["tier"] == "High").sum())))

    st.subheader("C. Budget optimizer")
    budget = st.number_input("Budget for PWD assistance (PHP)", 10000, 5000000, 300000, 10000, key="m7_budget")
    if st.button("Find the best plan for this budget", key="m7_go"):
        with st.spinner("Searching for the best use of the budget ..."):
            cur, bplan, spent = C.greedy_plan(res, scored, model, float(budget), costs, W, hi, med)
        st.session_state["m7_plan"] = (bplan, spent, int((cur["tier"] == "High").sum()),
                                       float(scored["risk_prob"].sum() - cur["risk_prob"].sum()),
                                       int((scored["tier"] == "High").sum()))
    if "m7_plan" in st.session_state:
        bplan, spent, high_after, avoided, high_before = st.session_state["m7_plan"]
        pt = pd.DataFrame({"Intervention": list(bplan), "PWDs reached": list(bplan.values()),
                           "Cost (PHP)": [bplan[k_] * costs[k_] for k_ in bplan]})
        st.dataframe(pt, hide_index=True)
        c = st.columns(3)
        c[0].metric("Spent (PHP)", "{:,.0f}".format(spent))
        c[1].metric("Expected cases avoided", "%.1f" % avoided)
        c[2].metric("High tier: before to after", "%d to %d" % (high_before, high_after))
        st.caption("The plan fills the budget in small batches with whichever action avoids the most expected cases per peso. "
                   "It is a starting point for MSWDO discussion, not an allocation decision.")

st.divider()
st.caption("Agusan del Sur State University - BS Information Systems - Capstone Project 1. "
           "Eligibility and clinical judgment stay with authorized LGU staff and licensed professionals.")
