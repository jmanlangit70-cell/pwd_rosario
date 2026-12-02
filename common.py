"""common.py - shared logic: loading, features, clustering, classification,
priority scoring, decision-support tables, what-if planner and exports.
No Streamlit / Plotly here, so it can be tested alone (selftest.py).
"""
from __future__ import annotations

import io
import math
import os
from datetime import date, timedelta
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             confusion_matrix, davies_bouldin_score, f1_score,
                             fbeta_score, precision_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from rules import *   # noqa: F401,F403
from rules import suggest_actions
from generate_data import make_synthetic

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pwd_rosario.csv")


def load_dataset(path: str = CSV_PATH):
    """Load pwd_rosario.csv if present, otherwise generate the synthetic register."""
    if os.path.exists(path):
        return load_uploaded(path), "csv"
    return make_synthetic(900), "generated"

def validate_upload(df: pd.DataFrame) -> list:
    """Return a list of plain-language problems (empty list = file is usable)."""
    problems = []
    miss = [c for c in REQUIRED_UPLOAD if c not in df.columns]
    if miss:
        return ["Missing columns: " + ", ".join(miss)]
    if df["pseudo_id"].duplicated().any():
        problems.append("pseudo_id is not unique.")
    must = ["reg_year", "age"] + WGSS + ["caregiver_available", "employment_status",
            "education_level", "travel_time_cat", "assistive_device_gap",
            "assistance_received_12m", "disability_type", "barangay", "sex"]
    for c in must:
        s = df[c]
        if s.isna().any() or (s.astype(str).str.strip() == "").any():
            problems.append(f"'{c}' has blank values (not allowed).")
    for c, allowed in [("employment_status", EMP_CATS), ("education_level", list(EDU_ORD)),
                       ("travel_time_cat", TRAVEL_CATS)]:
        bad = set(df[c].dropna().astype(str)) - set(allowed)
        if bad:
            problems.append(f"'{c}' has unknown values: {sorted(bad)[:4]}")
    bad = set(df["hh_income_band"].dropna().astype(str)) - set(INCOME_ORD)
    if bad:
        problems.append(f"'hh_income_band' has unknown values: {sorted(bad)[:4]}")
    for c in ["reg_year", "age"] + WGSS + ["caregiver_available", "assistive_device_gap",
                                           "assistance_received_12m"]:
        if pd.to_numeric(df[c], errors="coerce").isna().any():
            problems.append(f"'{c}' must be numeric.")
    return problems


def load_uploaded(file_like) -> pd.DataFrame:
    """Read a de-identified LGU CSV. 'None' and 'Not applicable' stay as categories."""
    raw = pd.read_csv(file_like, keep_default_na=False, na_values=[""])
    problems = validate_upload(raw)
    if problems:
        raise ValueError(" | ".join(problems))
    for c in ["reg_year", "age"] + WGSS + ["caregiver_available", "assistive_device_gap",
                                           "assistance_received_12m", "referral_flag"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0).astype(int)
    return add_derived(raw, use_given_target=True)


def template_csv_bytes(df: pd.DataFrame, rows: int = 25) -> bytes:
    return df[REQUIRED_UPLOAD].head(rows).to_csv(index=False).encode("utf-8")


def build_features(d: pd.DataFrame, income_fill: float = 0.0) -> pd.DataFrame:
    """Numeric model matrix from the nine registration-time predictors."""
    X = pd.DataFrame(index=d.index)
    X["age"] = pd.to_numeric(d["age"], errors="coerce")
    X["severity_ord"] = d["severity_level"].map(SEV_ORD)
    X["domains_affected"] = pd.to_numeric(d["domains_affected"], errors="coerce")
    X["caregiver_available"] = pd.to_numeric(d["caregiver_available"], errors="coerce")
    X["income_ord"] = d["hh_income_band"].map(INCOME_ORD)
    X["education_ord"] = d["education_level"].map(EDU_ORD)
    X["travel_ord"] = d["travel_time_cat"].map(TRAVEL_ORD)
    X["assistive_device_gap"] = pd.to_numeric(d["assistive_device_gap"], errors="coerce")
    for c in EMP_CATS:
        X["emp_" + c] = (d["employment_status"] == c).astype(int)
    X["income_ord"] = X["income_ord"].fillna(income_fill)
    return X.fillna(0).astype(float)


def leakage_table(feature_cols) -> pd.DataFrame:
    rows = [{"Excluded field": k, "Why it is excluded": v} for k, v in LEAK_REASON.items()]
    leaked = [c for c in feature_cols if c in LEAKY]
    return pd.DataFrame(rows), leaked


def consistency_checks(d: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(name, bad):
        rows.append({"Check": name, "Records failing": int(bad),
                     "Result": "PASS" if int(bad) == 0 else "CHECK"})
    add("pseudo_id is unique", d["pseudo_id"].duplicated().sum())
    add("No fully duplicated rows", d.duplicated().sum())
    add("Functional domain answers are 0-3",
        (~w_in(d[WGSS], 0, 3)).any(axis=1).sum())
    add("Age is between 0 and 120", (~pd.to_numeric(d["age"]).between(0, 120)).sum())
    add("Months since last service is 0-36 (blank allowed)",
        (~pd.to_numeric(d["months_since_last_service"], errors="coerce").dropna().between(0, 36)).sum())
    add("severity_level equals highest domain answer",
        (d[WGSS].max(axis=1).map({0: "Mild", 1: "Mild", 2: "Moderate", 3: "Severe"}) != d["severity_level"]).sum())
    add("domains_affected equals domains above 0", ((d[WGSS] > 0).sum(axis=1) != d["domains_affected"]).sum())
    add("overdue_review_flag matches months > 12",
        ((pd.to_numeric(d["months_since_last_service"], errors="coerce") > 12).astype(int)
         != d["overdue_review_flag"]).sum())
    return pd.DataFrame(rows)


def w_in(frame, lo, hi):
    return frame.apply(pd.to_numeric, errors="coerce").apply(lambda s: s.between(lo, hi))


def completeness_table(d: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in REQUIRED_UPLOAD if c in d.columns and c not in ("pseudo_id",)]
    rows = []
    for c in cols:
        s = d[c]
        blank = int(s.isna().sum())
        rows.append({"Attribute": c, "Blank cells": blank,
                     "% complete": round(100 * (1 - blank / max(len(d), 1)), 1),
                     "'None' kept as category": int((s.astype(str) == "None").sum()),
                     "'Not applicable' kept as category": int((s.astype(str) == "Not applicable").sum())})
    return pd.DataFrame(rows)


def label_reconciliation(d: pd.DataFrame) -> pd.DataFrame:
    p, s = d["target_provisional"] == 1, d["target_sensitivity"] == 1
    return pd.DataFrame({
        "Group": ["High priority under both definitions", "Provisional only",
                  "Sensitivity only", "Neither"],
        "Records": [int((p & s).sum()), int((p & ~s).sum()), int((~p & s).sum()), int((~p & ~s).sum())]})


# --------------------------------------------------------------------------
# Clustering + classification pipeline (Section 7)
# --------------------------------------------------------------------------
class Results:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _traits(Xall: pd.DataFrame, mask: np.ndarray):
    texts, actions = [], []
    scored = []
    for f, (pos, neg) in TRAIT_TEXT.items():
        sd = float(Xall[f].std()) or 1.0
        z = (float(Xall.loc[mask, f].mean()) - float(Xall[f].mean())) / sd
        if abs(z) >= .5:
            scored.append((abs(z), f, 1 if z > 0 else -1))
    scored.sort(reverse=True)
    for _, f, sgn in scored[:3]:
        texts.append(TRAIT_TEXT[f][0 if sgn > 0 else 1])
        a = TRAIT_ACTION.get((f, sgn))
        if a:
            actions.append(a)
    if not texts:
        texts = ["close to the municipal average"]
    if not actions:
        actions = ["Routine monitoring and periodic review"]
    return texts, actions


def _make_models(seed: int, n_pos_train: int):
    models = {"Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(C=.5, max_iter=2000)),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4 if n_pos_train >= 50 else 3, min_samples_leaf=15,
            random_state=seed)}
    dropped = []
    if n_pos_train >= 50:
        models["Random Forest"] = RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=1)
    else:
        dropped.append("Random Forest (fewer than 50 high-priority cases in training years)")
    return models, dropped


def _boot(yh, pred, proba, n_boot, rng):
    n = len(yh)
    rec, pr = [], []
    for _ in range(n_boot):
        ii = rng.integers(0, n, n)
        yb = yh[ii]
        if yb.sum() == 0:
            continue
        rec.append(((yb == 1) & (pred[ii] == 1)).sum() / yb.sum())
        if yb.sum() < n:
            pr.append(average_precision_score(yb, proba[ii]))
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v else (np.nan, np.nan)
    return ci(rec), ci(pr)


def _perm_importance(model, Xh, yh, cols, rng, repeats=5):
    if yh.sum() == 0:
        return pd.DataFrame({"predictor": list(FEATURE_GROUPS), "importance": 0.0, "sd": 0.0})
    base = average_precision_score(yh, model.predict_proba(Xh)[:, 1])
    rows = []
    for g, gc in FEATURE_GROUPS.items():
        idx = [cols.index(c) for c in gc]
        drops = []
        for _ in range(repeats):
            Xp = Xh.copy()
            perm = rng.permutation(len(Xh))
            Xp[:, idx] = Xh[perm][:, idx]
            drops.append(base - average_precision_score(yh, model.predict_proba(Xp)[:, 1]))
        rows.append((g, float(np.mean(drops)), float(np.std(drops))))
    return pd.DataFrame(rows, columns=["predictor", "importance", "sd"]).sort_values(
        "importance", ascending=False).reset_index(drop=True)


def run_pipeline(df: pd.DataFrame, target: str = "provisional", k: int = 4,
                 seed: int = SEED, n_boot: int = 300) -> Results:
    d = df.copy() if "target_provisional" in df.columns else add_derived(df)
    d = d.reset_index(drop=True)
    years = sorted(int(y) for y in d["reg_year"].unique())
    if len(years) < 2:
        raise ValueError("Need at least two registration years for a chronological split.")
    n_tr_years = min(max(1, int(round(len(years) * TRAIN_SHARE))), len(years) - 1)
    cut_year = years[n_tr_years - 1]
    train = (d["reg_year"] <= cut_year).to_numpy()
    hold = ~train
    ycol = "target_sensitivity" if target == "sensitivity" else "target_provisional"
    y = d[ycol].to_numpy().astype(int)
    if y[train].sum() < 10 or (1 - y[train]).sum() < 10 or y[hold].sum() < 1:
        raise ValueError("Too few high-priority cases for modelling in the training or hold-out years.")

    inc_fill = float(d.loc[train, "hh_income_band"].map(INCOME_ORD).median())
    inc_fill = 0.0 if math.isnan(inc_fill) else inc_fill
    X = build_features(d, inc_fill)
    cols = list(X.columns)
    Xn = X.to_numpy()
    scaler = StandardScaler().fit(Xn[train])
    Z = scaler.transform(Xn)

    # ---- clustering: K selection, stability, final profiles --------------
    krows = []
    for kk in range(2, 9):
        km = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(Z[train])
        lab = km.labels_
        krows.append({"k": kk, "inertia": float(km.inertia_),
                      "silhouette": float(silhouette_score(Z[train], lab)),
                      "davies_bouldin": float(davies_bouldin_score(Z[train], lab))})
    k_table = pd.DataFrame(krows)
    pool = k_table[(k_table.k >= 3) & (k_table.k <= 6)]
    rec_k = int(pool.loc[pool["silhouette"].idxmax(), "k"])
    k = int(min(max(k, 2), 8))
    labs = [KMeans(n_clusters=k, n_init=1, random_state=seed + s).fit_predict(Z[train]) for s in range(5)]
    aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(5) for j in range(i + 1, 5)]
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z[train])
    raw_lab = km.predict(Z)
    rate_raw = np.array([y[train & (raw_lab == c)].mean() if (train & (raw_lab == c)).any() else 0.0
                         for c in range(k)])
    order = np.argsort(-rate_raw)               # Profile A = highest observed rate
    label_map = np.empty(k, dtype=int)
    label_map[order] = np.arange(k)
    labels = label_map[raw_lab]
    names = {i: f"Profile {chr(65 + i)}" for i in range(k)}
    rate = {i: float(y[train & (labels == i)].mean()) if (train & (labels == i)).any() else 0.0
            for i in range(k)}
    rmin, rmax = min(rate.values()), max(rate.values())
    need = {i: ((rate[i] - rmin) / (rmax - rmin) if rmax > rmin else 0.0) for i in range(k)}

    prof_rows, trait_txt, trait_act = [], {}, {}
    for i in range(k):
        m = labels == i
        t, a = _traits(X, m)
        trait_txt[i], trait_act[i] = t, a
        sub = d[m]
        prof_rows.append({
            "Profile": names[i], "Records": int(m.sum()),
            "Share of PWDs (%)": round(100 * m.mean(), 1),
            "Observed high-priority rate (training)": round(rate[i], 3),
            "Average age": round(float(pd.to_numeric(sub["age"]).mean()), 1),
            "% Severe": round(100 * (sub["severity_level"] == "Severe").mean(), 1),
            "% caregiver available": round(100 * pd.to_numeric(sub["caregiver_available"]).mean(), 1),
            "% device gap": round(100 * pd.to_numeric(sub["assistive_device_gap"]).mean(), 1),
            "% not employed": round(100 * (sub["employment_status"] == "Not employed").mean(), 1),
            "% far from center": round(100 * (sub["travel_time_cat"] == "Far").mean(), 1),
            "Typical traits": "; ".join(t)})
    profiles = pd.DataFrame(prof_rows)

    # ---- classification ---------------------------------------------------
    n_pos_tr = int(y[train].sum())
    models, dropped = _make_models(seed, n_pos_tr)
    Xtr, ytr, Xh, yh = Xn[train], y[train], Xn[hold], y[hold]
    n_splits = int(max(2, min(5, n_pos_tr, len(ytr) - n_pos_tr)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    proba, thr, mrows, cms, imps = {}, {}, [], {}, {}
    for name, mdl in models.items():
        oof = cross_val_predict(clone(mdl), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        grid = np.round(np.arange(.10, .91, .05), 2)
        rec_g = np.array([recall_score(ytr, (oof >= g).astype(int), zero_division=0) for g in grid])
        f1_g = np.array([f1_score(ytr, (oof >= g).astype(int), zero_division=0) for g in grid])
        ok = rec_g >= RECALL_TARGET          # tuned inside the folds, never on the hold-out
        t = float(grid[np.where(ok)[0][np.argmax(f1_g[ok])]]) if ok.any() else float(grid[int(np.argmax(rec_g))])
        mdl.fit(Xtr, ytr)
        ph = mdl.predict_proba(Xh)[:, 1]
        pred = (ph >= t).astype(int)
        allp = np.zeros(len(d))
        allp[train] = oof
        allp[hold] = ph
        proba[name], thr[name] = allp, t
        tn, fp, fn, tp = confusion_matrix(yh, pred, labels=[0, 1]).ravel()
        cms[name] = np.array([[tn, fp], [fn, tp]])
        (rlo, rhi), (plo, phi) = _boot(yh, pred, ph, n_boot, rng)
        mrows.append({
            "Model": name, "Threshold": t,
            "CV recall (training)": recall_score(ytr, (oof >= t).astype(int), zero_division=0),
            "Recall": recall_score(yh, pred, zero_division=0), "Recall low": rlo, "Recall high": rhi,
            "Precision": precision_score(yh, pred, zero_division=0),
            "F1": f1_score(yh, pred, zero_division=0),
            "PR-AUC": average_precision_score(yh, ph), "PR-AUC low": plo, "PR-AUC high": phi,
            "ROC-AUC": roc_auc_score(yh, ph) if 0 < yh.sum() < len(yh) else np.nan,
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)})
        imps[name] = _perm_importance(mdl, Xh, yh, cols, rng)
    metrics = pd.DataFrame(mrows)
    base_rec = float(metrics.loc[metrics["Model"] == "Logistic Regression", "Recall"].iloc[0])
    metrics["Recall change vs Logistic Regression"] = metrics["Recall"] - base_rec
    _, leaked = leakage_table(cols)

    return Results(
        df=d, X=X, cols=cols, train=train, hold=hold, y=y, cut_year=cut_year,
        years=years, target=target, k=k, rec_k=rec_k, k_table=k_table,
        stability=float(np.mean(aris)), labels=labels, label_map=label_map,
        kmeans=km, scaler=scaler, income_fill=inc_fill, cluster_names=names,
        cluster_rate=rate, cluster_need=need, cluster_traits=trait_txt,
        cluster_actions=trait_act, profiles=profiles, models=models, proba=proba,
        thresholds=thr, metrics=metrics, cms=cms, importance=imps,
        dropped=dropped, leaked=leaked, n_pos_train=n_pos_tr,
        epv=n_pos_tr / len(PREDICTORS), n_splits=n_splits)


def apply_priority(res: Results, model: str, w=DEFAULT_WEIGHTS, hi=TIER_HIGH, med=TIER_MED) -> pd.DataFrame:
    wp, wc, wo = norm_weights(w)
    d = res.df.copy()
    d["risk_prob"] = res.proba[model]
    d["cluster_id"] = res.labels
    d["cluster_name"] = d["cluster_id"].map(res.cluster_names)
    d["cluster_need"] = d["cluster_id"].map(res.cluster_need)
    d["priority_score"] = wp * d["risk_prob"] + wc * d["cluster_need"] + wo * d["overdue_review_flag"]
    d["tier"] = tier_from_score(d["priority_score"], hi, med)
    d["split"] = np.where(res.train, "Training years", "Hold-out years")
    d["observed_label"] = res.y
    d["suggested_action"] = suggest_actions(d)
    months = pd.to_numeric(d["months_since_last_service"], errors="coerce")
    d["days_to_review_due"] = (OVERDUE_MONTHS - months) * 30
    d["rank"] = d["priority_score"].rank(ascending=False, method="first").astype(int)
    return d.sort_values("rank").reset_index(drop=True)


def suppress_counts(df: pd.DataFrame, cols, k: int = SMALL_N) -> pd.DataFrame:
    """Show counts of 1..k-1 as '<5'. Every column is returned as text."""
    out = df.copy()
    for c in cols:
        out[c] = [("<%d" % k) if (isinstance(v, (int, float, np.integer, np.floating))
                                   and not pd.isna(v) and 0 < v < k) else v for v in out[c]]
    return out.astype(str)


def area_summary(scored: pd.DataFrame) -> pd.DataFrame:
    g = scored.groupby("barangay")
    out = pd.DataFrame({
        "PWDs": g.size(),
        "High": g["tier"].apply(lambda s: int((s == "High").sum())),
        "Medium": g["tier"].apply(lambda s: int((s == "Medium").sum())),
        "Low": g["tier"].apply(lambda s: int((s == "Low").sum())),
        "Average score": g["priority_score"].mean().round(3)}).reset_index()
    out["% High"] = (100 * out["High"] / out["PWDs"]).round(1)
    top = scored[scored["tier"] == "High"].groupby("barangay")["suggested_action"] \
        .agg(lambda s: s.value_counts().index[0])
    out["Most common action (High tier)"] = out["barangay"].map(top).fillna("-")
    return out.sort_values("% High", ascending=False).reset_index(drop=True)


def threshold_counts(scored: pd.DataFrame) -> pd.DataFrame:
    ts = np.round(np.arange(.30, .81, .05), 2)
    return pd.DataFrame({"Score threshold": ts,
                         "PWDs flagged": [int((scored["priority_score"] >= t).sum()) for t in ts]})


def fairness_table(res: Results, model: str) -> pd.DataFrame:
    d = res.df[res.hold].copy()
    d["pred"] = (res.proba[model][res.hold] >= res.thresholds[model]).astype(int)
    d["y"] = res.y[res.hold]
    rows = []
    for col in ["sex", "age_group", "disability_type"]:
        for grp, sub in d.groupby(col):
            pos = int(sub["y"].sum())
            tp = int(((sub["y"] == 1) & (sub["pred"] == 1)).sum())
            rows.append({"Attribute": col, "Group": str(grp), "Hold-out PWDs": len(sub),
                         "High-priority cases": pos if pos >= SMALL_N else ("<%d" % SMALL_N if pos else "0"),
                         "Recall": (tp / pos) if pos >= SMALL_N else np.nan})
    return pd.DataFrame(rows)


def visit_schedule(scored: pd.DataFrame, visits_per_day=4, days_per_week=5, weeks=4,
                   tiers=("High",), start=None):
    q = scored[scored["tier"].isin(tiers)].copy()
    order = q.groupby("barangay")["priority_score"].max().sort_values(ascending=False).index
    q["_b"] = pd.Categorical(q["barangay"], categories=list(order), ordered=True)
    q = q.sort_values(["_b", "priority_score"], ascending=[True, False])
    if start is None:
        today = date.today()
        start = today + timedelta(days=((7 - today.weekday()) % 7) or 7)
    cap = int(visits_per_day * days_per_week * weeks)
    slots = q.head(cap).reset_index(drop=True)
    rows = []
    for n in range(len(slots)):
        day_n = n // visits_per_day
        wk, dow = divmod(day_n, days_per_week)
        rows.append({"Date": start + timedelta(weeks=wk, days=dow), "Week": wk + 1, "Day": dow,
                     "Barangay": slots.loc[n, "barangay"], "pseudo_id": slots.loc[n, "pseudo_id"],
                     "action": slots.loc[n, "suggested_action"]})
    cal = pd.DataFrame(rows, columns=["Date", "Week", "Day", "Barangay", "pseudo_id", "action"])
    if len(cal):
        agg = cal.groupby(["Date", "Week", "Day", "Barangay"]).agg(
            Visits=("pseudo_id", "size"), Main_action=("action", lambda s: s.value_counts().index[0]),
            IDs=("pseudo_id", lambda s: ", ".join(s))).reset_index()
        agg["Weekday"] = [pd.Timestamp(x).day_name() for x in agg["Date"]]
    else:
        agg = pd.DataFrame(columns=["Date", "Week", "Day", "Barangay", "Visits", "Main_action", "IDs", "Weekday"])
    per_week = max(1, visits_per_day * days_per_week)
    return agg, int(len(q) - len(slots)), int(math.ceil(len(q) / per_week)) if len(q) else 0


def apply_intervention(res, cur, model, name, units, w, hi, med):
    """Give `name` to the `units` highest-scoring eligible PWDs (not Low tier).
    Returns (new_frame, number_of_PWDs_reached). Uses the fitted model; this is an
    association-based estimate, not proof of causal effect."""
    spec = INTERVENTIONS[name]
    wp, wc, wo = norm_weights(w)
    elig = cur[spec["eligible"](cur) & (cur["tier"] != "Low")] \
        .sort_values("priority_score", ascending=False)
    idx = elig.index[:int(units)]
    if len(idx) == 0:
        return cur, 0
    old = cur.loc[idx]
    new = old.copy()
    for col, val in spec["changes"].items():
        new[col] = val
    mdl = res.models[model]
    X_old = build_features(old, res.income_fill).to_numpy()
    X_new = build_features(new, res.income_fill).to_numpy()
    dp = mdl.predict_proba(X_new)[:, 1] - mdl.predict_proba(X_old)[:, 1]
    new_cl = res.label_map[res.kmeans.predict(res.scaler.transform(X_new))]
    new_need = pd.Series(new_cl, index=idx).map(res.cluster_need).to_numpy()
    d_need = new_need - old["cluster_need"].to_numpy()
    d_over = new["overdue_review_flag"].to_numpy() - old["overdue_review_flag"].to_numpy()
    score = np.clip(old["priority_score"].to_numpy() + wp * dp + wc * d_need + wo * d_over, 0, 1)
    out = cur.copy()
    for col in spec["changes"]:
        out.loc[idx, col] = new[col].to_numpy()
    out.loc[idx, "cluster_id"] = new_cl
    out.loc[idx, "cluster_need"] = new_need
    out.loc[idx, "risk_prob"] = np.clip(old["risk_prob"].to_numpy() + dp, 0, 1)
    out.loc[idx, "priority_score"] = score
    out.loc[idx, "tier"] = tier_from_score(score, hi, med)
    return out, int(len(idx))


def simulate_plan(res, scored, model, plan: dict, costs: dict, w, hi, med):
    """plan = {intervention: units}. Returns (after_frame, summary_table).
    'Expected cases avoided' = drop in the sum of predicted risk (model-based)."""
    cur, rows = scored.copy(), []
    for name, units in plan.items():
        if units <= 0:
            continue
        b_high, b_risk = int((cur["tier"] == "High").sum()), float(cur["risk_prob"].sum())
        cur, n = apply_intervention(res, cur, model, name, units, w, hi, med)
        avoided = b_risk - float(cur["risk_prob"].sum())
        cost = n * costs[name]
        rows.append({"Intervention": name, "PWDs reached": n, "Cost (PHP)": cost,
                     "Expected cases avoided": round(avoided, 2),
                     "High-tier moved down": b_high - int((cur["tier"] == "High").sum()),
                     "PHP per case avoided": round(cost / avoided) if avoided > 0.01 else None})
    cols = ["Intervention", "PWDs reached", "Cost (PHP)", "Expected cases avoided",
            "High-tier moved down", "PHP per case avoided"]
    return cur, pd.DataFrame(rows, columns=cols)


WELFARE_INTERVENTIONS = [DEVICE, CAREGIVER, OUTREACH]   # review catch-up is administrative


def greedy_plan(res, scored, model, budget, costs, w, hi, med, batch=15, max_iter=60):
    """Spend `budget` in small batches on whichever welfare intervention avoids the
    most expected unmet-need cases per peso (High-tier moves add a small bonus)."""
    cur, spent = scored.copy(), 0.0
    plan = {n: 0 for n in WELFARE_INTERVENTIONS}
    for _ in range(max_iter):
        b_high, b_risk = int((cur["tier"] == "High").sum()), float(cur["risk_prob"].sum())
        best = None
        for name in WELFARE_INTERVENTIONS:
            room = int((budget - spent) // costs[name])
            if room <= 0:
                continue
            trial, n = apply_intervention(res, cur, model, name, min(batch, room), w, hi, med)
            if n == 0:
                continue
            value = (b_risk - float(trial["risk_prob"].sum())) \
                + .5 * (b_high - int((trial["tier"] == "High").sum()))
            ratio = value / (n * costs[name])
            if value > 1e-9 and (best is None or ratio > best[0]):
                best = (ratio, name, trial, n)
        if best is None:
            break
        _, name, cur, n = best
        plan[name] += n
        spent += n * costs[name]
    return cur, plan, spent


def explain_person(res, scored, pseudo_id, model, w):
    """Why this tier? score components + top logistic-regression drivers."""
    wp, wc, wo = norm_weights(w)
    row = scored[scored["pseudo_id"] == pseudo_id]
    if row.empty:
        return None
    row = row.iloc[0]
    comp = pd.DataFrame({
        "Component": ["Predicted risk (model)", "Profile need (cluster)", "Overdue review"],
        "Contribution": [wp * row["risk_prob"], wc * row["cluster_need"], wo * row["overdue_review_flag"]]})
    x = build_features(scored[scored["pseudo_id"] == pseudo_id], res.income_fill).to_numpy()
    lr = res.models["Logistic Regression"]
    z = lr.named_steps["standardscaler"].transform(x)[0]
    coef = lr.named_steps["logisticregression"].coef_[0]
    friendly = {"age": "Age", "severity_ord": "Severity", "domains_affected": "Domains affected",
                "caregiver_available": "Caregiver available", "income_ord": "Income band",
                "education_ord": "Education", "travel_ord": "Travel time",
                "assistive_device_gap": "Assistive device gap"}
    drivers = pd.DataFrame({"Factor": [friendly.get(c, c.replace("emp_", "Employment: ")) for c in res.cols],
                            "Effect on risk": coef * z})
    drivers = drivers.reindex(drivers["Effect on risk"].abs().sort_values(ascending=False).index).head(5)
    return row, comp, drivers.reset_index(drop=True)


def priority_csv(scored: pd.DataFrame) -> bytes:
    """Staff priority list. No purok and no exact age. disability_type is hidden
    where fewer than 5 PWDs share the same barangay + age group + type."""
    d = scored.sort_values("rank").copy()
    size = d.groupby(["barangay", "age_group", "disability_type"])["pseudo_id"].transform("size")
    d["disability_type"] = np.where(size < SMALL_N, "Suppressed (<5)", d["disability_type"])
    out = d[["rank", "pseudo_id", "barangay", "age_group", "disability_type", "severity_level",
             "cluster_name", "tier", "priority_score", "suggested_action",
             "overdue_review_flag"]].copy()
    out["priority_score"] = out["priority_score"].round(3)
    return out.to_csv(index=False).encode("utf-8")


def _t(s) -> str:
    """Make text safe for the built-in PDF fonts."""
    s = str(s)
    for a, b in {"\u2265": ">=", "\u2264": "<=", "\u20b1": "PHP ", "\u2013": "-", "\u2014": "-",
                 "\u2019": "'", "\u0394": "change "}.items():
        s = s.replace(a, b)
    return escape(s.encode("latin-1", "ignore").decode("latin-1"))


def _pdf_table(data, widths, style_sheet):
    from reportlab.lib import colors
    from reportlab.platypus import Paragraph, Table, TableStyle
    small = style_sheet["BodyText"].clone("small")
    small.fontSize, small.leading = 7.5, 9
    rows = [[Paragraph(_t(c), small) for c in r] for r in data]
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9e2ec")),
                           ("GRID", (0, 0), (-1, -1), .3, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def make_summary_pdf(res, scored, model, w, hi, med, synthetic: bool) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    ss = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title="PWD Welfare Risk Profiling - Municipal Summary")
    st = []
    st.append(Paragraph("PWD Welfare Risk Profiling - Municipal Summary", ss["Title"]))
    st.append(Paragraph("Rosario, Agusan del Sur - prepared for the Municipal Mayor and the MSWDO", ss["Normal"]))
    st.append(Paragraph(_t("Generated " + date.today().isoformat()), ss["Normal"]))
    st.append(Spacer(1, 6))
    if synthetic:
        st.append(Paragraph("<b><font color='#b00020'>SYNTHETIC DEMONSTRATION DATA. Values are illustrative "
                            "and are not study findings.</font></b>", ss["Normal"]))
    st.append(Paragraph("<i>This report is a screening aid. It does not decide eligibility and does not "
                        "replace assessment by social workers and health professionals.</i>", ss["Normal"]))
    st.append(Spacer(1, 8))
    m = res.metrics[res.metrics["Model"] == model].iloc[0]
    tc = scored["tier"].value_counts()
    cnt = lambda v: "<5" if 0 < v < SMALL_N else str(int(v))
    st.append(Paragraph("1. Key figures", ss["Heading2"]))
    st.append(_pdf_table([
        ["Item", "Value"],
        ["Records analysed", str(len(scored))],
        ["Target definition", "Sensitivity (stricter)" if res.target == "sensitivity" else "Provisional"],
        ["Scoring model", model],
        ["Hold-out recall (high-priority class)",
         f"{m['Recall']:.2f} (95% CI {m['Recall low']:.2f} to {m['Recall high']:.2f}); target 0.70"],
        ["High / Medium / Low tier",
         f"{cnt(tc.get('High', 0))} / {cnt(tc.get('Medium', 0))} / {cnt(tc.get('Low', 0))}"],
        ["Score weights (risk / profile / overdue)", " / ".join(f"{x:.2f}" for x in norm_weights(w))],
        ["Tier cut-offs", f"High >= {hi:.2f}; Medium {med:.2f} to {hi - .01:.2f}; Low < {med:.2f}"]],
        [6.5 * cm, 11 * cm], ss))
    st.append(Paragraph("2. Priority tiers by barangay (counts under 5 shown as <5)", ss["Heading2"]))
    a = area_summary(scored)[["barangay", "PWDs", "High", "Medium", "Low", "% High"]]
    a = suppress_counts(a, ["PWDs", "High", "Medium", "Low"])
    st.append(_pdf_table([list(a.columns)] + a.values.tolist(), [4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm], ss))
    st.append(Paragraph("3. Need profiles (clusters)", ss["Heading2"]))
    p = res.profiles[["Profile", "Records", "Observed high-priority rate (training)", "Typical traits"]]
    st.append(_pdf_table([list(p.columns)] + p.values.tolist(), [2.2 * cm, 1.8 * cm, 3.5 * cm, 10 * cm], ss))
    st.append(Paragraph("4. Model comparison on the later (hold-out) years", ss["Heading2"]))
    mm = res.metrics[["Model", "Recall", "Precision", "F1", "PR-AUC", "ROC-AUC"]].round(3)
    st.append(_pdf_table([list(mm.columns)] + mm.values.tolist(), [4.5 * cm] + [2.6 * cm] * 5, ss))
    doc.build(st)
    return buf.getvalue()


def make_followup_pdf(scored: pd.DataFrame, barangay: str, synthetic: bool) -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    ss = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm, title="Barangay follow-up list")
    st = [Paragraph(_t(f"Follow-up list - {barangay}"), ss["Title"]),
          Paragraph("Prepared by LGU staff. Contains pseudonymous IDs only; staff match IDs to people inside the LGU. "
                    "A social worker reviews every listed person.", ss["Normal"])]
    if synthetic:
        st.append(Paragraph("<b><font color='#b00020'>SYNTHETIC DEMONSTRATION DATA</font></b>", ss["Normal"]))
    st.append(Spacer(1, 6))
    q = scored[(scored["barangay"] == barangay) & (scored["tier"].isin(["High", "Medium"]))].sort_values("rank")
    data = [["Rank", "Pseudo ID", "Purok", "Tier", "Suggested action", "Visit date / notes"]]
    for _, r in q.iterrows():
        data.append([r["rank"], r["pseudo_id"], r["purok"], r["tier"], r["suggested_action"], ""])
    if len(data) == 1:
        data.append(["-", "No High or Medium tier PWDs", "", "", "", ""])
    st.append(_pdf_table(data, [1.2 * cm, 2.2 * cm, 2 * cm, 1.8 * cm, 5.6 * cm, 5.2 * cm], ss))
    doc.build(st)
    return buf.getvalue()

