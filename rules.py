"""rules.py - the written rules of the study: schema, label definitions,
priority-score weights, tier cut-offs, suggested-action rules and the
what-if intervention catalogue.  Change numbers here (or on the dashboard
sidebar) after they are agreed with the LGU / MSWDO.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Default priority score (Section 7.4): 0.5*risk + 0.3*profile need + 0.2*overdue
DEFAULT_WEIGHTS = (0.5, 0.3, 0.2)
TIER_HIGH, TIER_MED = 0.60, 0.35          # High >= 0.60, Medium 0.35-0.59, Low < 0.35
OVERDUE_MONTHS = 12                       # to be agreed with the LGU
RECALL_TARGET = 0.70                      # Objective 3
SILHOUETTE_MIN = 0.25                     # Objective 2
TRAIN_SHARE = 0.60                        # first ~3/5 of years train, later years hold-out

SEED = 2026

SMALL_N = 5  # counts below this are suppressed ("<5")

# --------------------------------------------------------------------------
# Schema (Section 6.2 of the proposal)
# --------------------------------------------------------------------------
# Replace these placeholder names with the 11 real barangays of Rosario.
BARANGAYS = [f"Barangay {i:02d}" for i in range(1, 12)]

BRGY_TRAVEL_P = [  # probability of Near / Mid / Far travel time per barangay
    [.80, .15, .05], [.75, .20, .05], [.65, .25, .10], [.50, .35, .15],
    [.40, .40, .20], [.30, .45, .25], [.20, .45, .35], [.15, .40, .45],
    [.10, .35, .55], [.05, .30, .65], [.05, .25, .70]]

DISABILITY_TYPES = ["Physical", "Visual", "Hearing", "Speech", "Intellectual",
                    "Learning", "Mental", "Psychosocial", "Chronic illness", "Multiple"]

TYPE_P = [.28, .12, .12, .05, .10, .06, .05, .07, .10, .05]

WGSS = ["wgss_seeing", "wgss_hearing", "wgss_walking",
        "wgss_cognition", "wgss_selfcare", "wgss_communication"]

TYPE_DOMAINS = {  # probability that each domain is affected (1.0 = always)
    "Physical": {"walking": 1.0, "selfcare": .25},
    "Visual": {"seeing": 1.0, "walking": .10},
    "Hearing": {"hearing": 1.0, "communication": .30},
    "Speech": {"communication": 1.0},
    "Intellectual": {"cognition": 1.0, "selfcare": .60, "communication": .50},
    "Learning": {"cognition": 1.0, "communication": .20},
    "Mental": {"cognition": 1.0, "selfcare": .30},
    "Psychosocial": {"cognition": 1.0, "communication": .30, "selfcare": .20},
    "Chronic illness": {"walking": 1.0, "selfcare": .40},
    "Multiple": {"walking": 1.0, "seeing": .50, "hearing": .50,
                 "cognition": .50, "selfcare": .60, "communication": .40}}

LEVEL_P = {0: [.80, .18, .02], 1: [.20, .60, .20], 2: [.05, .35, .60]}

SEV_ORD = {"Mild": 0, "Moderate": 1, "Severe": 2}

INCOME_ORD = {"Low": 0, "Lower-middle": 1, "Middle or higher": 2}

EDU_ORD = {"None": 0, "Elementary": 1, "High school": 2, "Post-secondary": 3}

TRAVEL_CATS = ["Near", "Mid", "Far"]

TRAVEL_ORD = {"Near": 0, "Mid": 1, "Far": 2}

EMP_CATS = ["Employed", "Self-employed", "Not employed", "Not applicable"]

AGE_GROUPS = ["0-17", "18-24", "25-44", "45-59", "60+"]

ASSIST_TYPES = ["Medical", "Educational", "Livelihood", "Assistive device", "Cash"]

TIERS = ["High", "Medium", "Low"]

PREDICTORS = ["age", "severity_level", "domains_affected", "caregiver_available",
              "hh_income_band", "employment_status", "education_level",
              "travel_time_cat", "assistive_device_gap"]

FEATURE_GROUPS = {
    "age": ["age"], "severity_level": ["severity_ord"],
    "domains_affected": ["domains_affected"],
    "caregiver_available": ["caregiver_available"],
    "hh_income_band": ["income_ord"],
    "employment_status": ["emp_" + c for c in EMP_CATS],
    "education_level": ["education_ord"], "travel_time_cat": ["travel_ord"],
    "assistive_device_gap": ["assistive_device_gap"]}

REQUIRED_UPLOAD = (["pseudo_id", "reg_year", "barangay", "purok", "age", "sex",
                    "disability_type"] + WGSS +
                   ["caregiver_available", "hh_income_band", "employment_status",
                    "education_level", "travel_time_cat", "assistive_device_gap",
                    "pwd_id_status", "philhealth_member", "months_since_last_service",
                    "assistance_received_12m", "assistance_type", "referral_flag"])

LEAKY = (["assistance_received_12m", "assistance_type", "referral_flag",
          "months_since_last_service", "overdue_review_flag", "high_priority_need",
          "target_provisional", "target_sensitivity", "barangay", "purok", "sex",
          "disability_type", "pwd_id_status", "philhealth_member", "reg_year",
          "pseudo_id"] + WGSS)

LEAK_REASON = {
    "assistance_received_12m": "Outcome field - never a predictor",
    "assistance_type": "Outcome field - never a predictor",
    "referral_flag": "Reflects staff judgment; would make the label circular",
    "months_since_last_service": "Snapshot field - priority score only",
    "overdue_review_flag": "Snapshot field - priority score only",
    "high_priority_need": "This is the target", "barangay": "Area grouping only",
    "purok": "Area grouping only", "sex": "Fairness audit only",
    "disability_type": "Display / fairness audit only",
    "pwd_id_status": "Display only", "philhealth_member": "Display only",
    "reg_year": "Used for the chronological split only",
    "pseudo_id": "Identifier", "wgss_*": "Raw domains - only the derived severity and domain count are used"}

TIER_COLORS = {"High": "#c0392b", "Medium": "#e6a23c", "Low": "#2e8b57"}

def add_derived(df: pd.DataFrame, use_given_target: bool = False) -> pd.DataFrame:
    """Add derived fields: severity, domain count, age group, overdue flag, targets."""
    d = df.copy()
    w = d[WGSS].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    mx = w.max(axis=1).to_numpy()
    d["severity_level"] = np.select([mx >= 3, mx == 2], ["Severe", "Moderate"], default="Mild")
    d["domains_affected"] = (w > 0).sum(axis=1).astype(int)
    age = pd.to_numeric(d["age"], errors="coerce")
    d["age_group"] = np.select(
        [age <= 17, age <= 24, age <= 44, age <= 59], AGE_GROUPS[:4], default=AGE_GROUPS[4])
    months = pd.to_numeric(d["months_since_last_service"], errors="coerce")
    d["overdue_review_flag"] = (months > OVERDUE_MONTHS).astype(int)
    no_help = pd.to_numeric(d["assistance_received_12m"], errors="coerce").fillna(0).astype(int) == 0
    mod_sev = d["severity_level"].isin(["Moderate", "Severe"])
    given = use_given_target and "high_priority_need" in d.columns \
        and d["high_priority_need"].notna().all()
    if given:
        d["target_provisional"] = pd.to_numeric(d["high_priority_need"]).astype(int)
    else:
        d["target_provisional"] = (mod_sev & no_help).astype(int)
    gap = pd.to_numeric(d["assistive_device_gap"], errors="coerce").fillna(0)
    cg = pd.to_numeric(d["caregiver_available"], errors="coerce").fillna(0)
    sens = (no_help & (d["severity_level"] == "Severe")) | \
           (no_help & (d["severity_level"] == "Moderate") & ((gap == 1) | (cg == 0)))
    d["target_sensitivity"] = sens.astype(int)
    d["high_priority_need"] = d["target_provisional"]
    return d

TRAIT_TEXT = {
    "age": ("older on average", "younger on average"),
    "severity_ord": ("more severe difficulty", "milder difficulty"),
    "domains_affected": ("difficulty in several domains", "difficulty in one domain"),
    "caregiver_available": ("caregiver usually available", "caregiver often not available"),
    "income_ord": ("higher household income", "low household income"),
    "travel_ord": ("far from the municipal center", "near the municipal center"),
    "assistive_device_gap": ("assistive device often missing", "few device gaps"),
    "emp_Not employed": ("mostly not employed", "mostly employed or self-employed"),
    "education_ord": ("higher schooling", "little or no schooling")}

TRAIT_ACTION = {  # (feature, direction) -> candidate management action
    ("severity_ord", 1): "Scheduled home visit or reassessment",
    ("caregiver_available", -1): "Home visit and caregiver support",
    ("assistive_device_gap", 1): "Assistive device request with the RHU",
    ("travel_ord", 1): "Outreach days for assessment and PWD ID processing",
    ("emp_Not employed", 1): "Livelihood and skills linkage",
    ("education_ord", -1): "Coordinate with schools on inclusive education",
    ("income_ord", -1): "Refer to the MSWDO for assessment of assistance"}

def norm_weights(w):
    w = np.array(w, dtype=float)
    return tuple(w / w.sum()) if w.sum() > 0 else (.5, .3, .2)

def tier_from_score(s, hi, med):
    s = np.asarray(s, dtype=float)
    return np.where(s >= hi, "High", np.where(s >= med, "Medium", "Low"))

# --------------------------------------------------------------------------
# UNIQUE FEATURE: What-If Planner (intervention simulator + "Why this tier?")
# --------------------------------------------------------------------------








def suggest_actions(d):
    """Rule-based suggested action per PWD (first matching rule wins)."""
    age = pd.to_numeric(d["age"], errors="coerce")
    conds = [
        (pd.to_numeric(d["assistive_device_gap"]) == 1).to_numpy(),
        ((d["severity_level"] == "Severe") & (pd.to_numeric(d["caregiver_available"]) == 0)).to_numpy(),
        (d["pwd_id_status"] == "No ID").to_numpy(),
        ((age >= 5) & (age <= 17) & (d["education_level"] == "None")).to_numpy(),
        ((age >= 18) & (age <= 59) & (d["employment_status"] == "Not employed")).to_numpy(),
        ((d["overdue_review_flag"] == 1) | (d["tier"] == "High")).to_numpy()]
    choices = ["Referral for assistive device", "Home visit and caregiver support",
               "Help with PWD ID application", "Educational linkage",
               "Livelihood linkage", "Home visit or reassessment"]
    return np.select(conds, choices, default="Routine monitoring")


# What-if planner (unique feature): intervention names, default unit costs and rules.
DEVICE = "Assistive device distribution"
CAREGIVER = "Caregiver support (training / respite)"
OUTREACH = "Outreach / mobile assessment day"
REVIEW = "Overdue review catch-up"
DEFAULT_COSTS = {DEVICE: 8000, CAREGIVER: 6000, OUTREACH: 1500, REVIEW: 500}  # PHP per PWD - ASSUMPTIONS
INTERVENTIONS = {
    DEVICE: {"eligible": lambda d: pd.to_numeric(d["assistive_device_gap"]) == 1,
             "changes": {"assistive_device_gap": 0}},
    CAREGIVER: {"eligible": lambda d: pd.to_numeric(d["caregiver_available"]) == 0,
                "changes": {"caregiver_available": 1}},
    OUTREACH: {"eligible": lambda d: d["travel_time_cat"] == "Far",
               "changes": {"travel_time_cat": "Mid"}},
    REVIEW: {"eligible": lambda d: d["overdue_review_flag"] == 1,
             "changes": {"overdue_review_flag": 0, "months_since_last_service": 0}}}
