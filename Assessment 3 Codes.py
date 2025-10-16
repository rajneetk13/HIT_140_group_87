"""
The following codes are written for Investigation B as part of Assessment 3
"""

# Importing libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve


# Defining file paths (edit if files are stored elsewhere)
DATASET1_PATH = "dataset1.csv"
DATASET2_PATH = "dataset2.csv"

# Loading CSV files into DataFrames
# The following block reads each dataset with default UTF-8 encoding
df1 = pd.read_csv(DATASET1_PATH)
df2 = pd.read_csv(DATASET2_PATH)

# Validating required columns
# The following lists define the columns expected by later steps
expected_df1 = [
    "start_time", "bat_landing_to_food", "habit",
    "rat_period_start", "rat_period_end", "seconds_after_rat_arrival",
    "risk", "reward", "month", "sunset_time", "hours_after_sunset", "season"
]
expected_df2 = [
    "time", "month", "hours_after_sunset",
    "bat_landing_number", "food_availability",
    "rat_minutes", "rat_arrival_number"
]

# Printing quick shapes for confirmation
print(f"Loaded dataset1: {df1.shape[0]} rows × {df1.shape[1]} columns")
print(f"Loaded dataset2: {df2.shape[0]} rows × {df2.shape[1]} columns")

"""
Parsing datetime (Engineering components as per the brief requirements)

Outputs added to dataframe1:
- landing_dt: parsed landing timestamp
- log_secs: log1p(seconds_after_rat_arrival) with negatives converted to NaN
- log_latency: log1p(bat_landing_to_food) with negatives converted to NaN
- habit: normalised lowercase categorical text

Outputs added to dataframe2:
- period_start, period_end: 30-min window bounds
- season: 0 for winter (months 0–2), 1 for spring (months 3–6)
"""

# The following lines converts columns that should be numeric for the modeling
numeric_df1 = [
    "bat_landing_to_food", "seconds_after_rat_arrival",
    "risk", "reward", "month", "hours_after_sunset", "season"
]
for c in numeric_df1:
    if c in df1.columns:
        df1[c] = pd.to_numeric(df1[c], errors="coerce")

numeric_df2 = [
    "month", "hours_after_sunset",
    "bat_landing_number", "food_availability",
    "rat_minutes", "rat_arrival_number"
]
for c in numeric_df2:
    if c in df2.columns:
        df2[c] = pd.to_numeric(df2[c], errors="coerce")

# Parsing datetime columns in dataset1
# The following lines will parse potentially irregular time strings to datetime.
if "start_time" in df1.columns:
    df1["landing_dt"] = pd.to_datetime(df1["start_time"], dayfirst=True, errors="coerce")
if "sunset_time" in df1.columns:
    df1["sunset_time"] = pd.to_datetime(df1["sunset_time"], dayfirst=True, errors="coerce")
if "rat_period_start" in df1.columns:
    df1["rat_period_start"] = pd.to_datetime(df1["rat_period_start"], dayfirst=True, errors="coerce")
if "rat_period_end" in df1.columns:
    df1["rat_period_end"] = pd.to_datetime(df1["rat_period_end"], dayfirst=True, errors="coerce")

# Parsing datetime columns in dataset2 and creating the period window
# The following statements create a 30-minute observation windows for each row.
if "time" in df2.columns:
    df2["period_start"] = pd.to_datetime(df2["time"], dayfirst=True, errors="coerce")
    df2["period_end"] = df2["period_start"] + pd.Timedelta(minutes=30)

# Normalising the categorical values
# The following line standardises the habit text to lowercase and removing space.
if "habit" in df1.columns:
    df1["habit"] = (
        df1["habit"]
        .astype("string")
        .str.strip()
        .str.lower()
        .fillna("unknown")
    )

# The following rules set negative value ranges to NaN to avoid invalid logs.
if "bat_landing_to_food" in df1.columns:
    df1.loc[df1["bat_landing_to_food"] < 0, "bat_landing_to_food"] = np.nan
if "seconds_after_rat_arrival" in df1.columns:
    df1.loc[df1["seconds_after_rat_arrival"] < 0, "seconds_after_rat_arrival"] = np.nan

if "seconds_after_rat_arrival" in df1.columns:
    df1["log_secs"] = np.log1p(df1["seconds_after_rat_arrival"])
if "bat_landing_to_food" in df1.columns:
    df1["log_latency"] = np.log1p(df1["bat_landing_to_food"])

# The following line maps months 0–2 for winter (0) and months more than 3 to spring (1).
if "month" in df2.columns:
    df2["season"] = (df2["month"] >= 3).astype("int8")

"""
Joining the two tables: landing-level events (df1) to 30-minute period context (df2)

The following lines will:
1) Retain only the period columns required for Investigation B.
2) Sort both tables on the basis of join keys.
3) Performs a backward, 30-minute-tolerance join from each landing to the most recent period start.
4) Will only keep  the landing values that  fall under the matched [period_start, period_end] window.
"""

cols = ["period_start","period_end","rat_arrival_number","rat_minutes",
        "hours_after_sunset","food_availability","season","month"]

df1s = df1.sort_values("landing_dt")
df2s = df2.sort_values("period_start")[cols]

merged = pd.merge_asof(df1s, df2s,
                       left_on="landing_dt", right_on="period_start",
                       direction="backward", tolerance=pd.Timedelta("30min"))

merged = merged[merged["landing_dt"].between(merged["period_start"], merged["period_end"], inclusive="left")].copy()

print(f"Merged table: {merged.shape[0]} rows, {merged.shape[1]} columns")

print(merged.describe(include='number').T.to_string())



# The following lines will normalises duplicate names created by the time-based join.
for col in ["season", "hours_after_sunset"]:
    if f"{col}_y" in merged.columns:
        merged[col] = merged[f"{col}_y"]
    elif f"{col}_x" in merged.columns:
        merged[col] = merged[f"{col}_x"]
        
# The following lines display medians overall and by season for rat activity and time-of-night.
overall_medians = df2[["rat_arrival_number","hours_after_sunset"]].median().round(2)
by_season_medians = df2.groupby("season")[["rat_arrival_number","hours_after_sunset"]].median().round(2)

print("\nOverall medians:\n", overall_medians.to_string())
print("\nMedians by season:\n", by_season_medians.to_string())


'''
Overall, two models will be used for this assessment in order to achieve the objectives for Investigation B

Model 1: OLS (period-level)
'''

# The following lines fits a simple OLS funtion: bat_landing_number ~ season + controls.
m1_df = df2.dropna(subset=["bat_landing_number", "season", "rat_arrival_number",
                           "hours_after_sunset", "food_availability"])
m1 = smf.ols(
    "bat_landing_number ~ season + rat_arrival_number + hours_after_sunset + food_availability",
    data=m1_df
).fit()

# Printing Summary Statistics
print("\n=== Model 1: OLS (period level) ===")
print(m1.summary().tables[1])
ci = m1.conf_int().loc["season"]
print(f"Season beta = {m1.params['season']:.3f}, 95% CI = ({ci[0]:.3f}, {ci[1]:.3f})")

# The following will print the mean bat landings by season and plot the graph
ax = m1_df.groupby("season")["bat_landing_number"].mean().plot(kind="bar")
ax.set_title("Mean bat landings per period by season (0=winter, 1=spring)")
ax.set_xlabel("season"); ax.set_ylabel("bat_landing_number")
for p in ax.patches:
    ax.annotate(f"{p.get_height():.1f}", (p.get_x()+p.get_width()/2, p.get_height()),
                ha="center", va="bottom", xytext=(0, 3), textcoords="offset points")
plt.tight_layout(); plt.savefig("landings_by_season.png", dpi=180); plt.close

'''
Model 2: Logistic regression (landing-level)
'''

# The following block fits a simple logistic model
# Model: risk ~ season + log_secs + controls

m2_df = merged.dropna(subset=["risk", "season", "log_secs",
                              "rat_arrival_number", "hours_after_sunset"]).copy()
tr_idx, te_idx = train_test_split(
    m2_df.index, test_size=0.30, random_state=42, stratify=m2_df["risk"].astype(int)
)
m2_tr, m2_te = m2_df.loc[tr_idx], m2_df.loc[te_idx]

m2 = smf.logit(
    "risk ~ season + log_secs + rat_arrival_number + hours_after_sunset",
    data=m2_tr
).fit(disp=0)

print("\n=== Model 2: Logistic regression (landing level) ===")
print(m2.summary().tables[1])
print("Odds Ratios:\n", np.exp(m2.params).round(3))

# The following lines will calculate the out-of-sample metrics and will create the ROC curve
m2_te["p"] = m2.predict(m2_te)
yhat = (m2_te["p"] >= 0.5).astype(int)
auc2 = roc_auc_score(m2_te["risk"], m2_te["p"])
acc2 = accuracy_score(m2_te["risk"], yhat)
cm2  = confusion_matrix(m2_te["risk"], yhat)
print(f"AUC = {auc2:.3f}  Accuracy = {acc2:.3f}\nConfusion Matrix:\n{cm2}")

fpr, tpr, _ = roc_curve(m2_te["risk"], m2_te["p"])
plt.plot(fpr, tpr, label=f"AUC={auc2:.3f}")
plt.plot([0,1],[0,1],"--")
plt.title("Logistic regression ROC")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.legend(); plt.tight_layout(); plt.savefig("logit_roc.png", dpi=180); plt.close()

# The following will create the graph which shows the risk-taking rate by season
ax = merged.groupby("season")["risk"].mean().plot(kind="bar")
ax.set_title("Risk-taking probability by season (0=winter, 1=spring)")
ax.set_xlabel("season"); ax.set_ylabel("mean(risk)")
for p in ax.patches:
    ax.annotate(f"{p.get_height():.2f}", (p.get_x()+p.get_width()/2, p.get_height()),
                ha="center", va="bottom", xytext=(0, 3), textcoords="offset points")
plt.tight_layout(); plt.savefig("risk_by_season.png", dpi=180); plt.close()

# End of the Program
