# Identifying Abnormal Electricity Patterns in a Company
# Dataset: Steel Industry Energy Consumption (UCI Machine Learning Repository, id 851)
#   A steel company in South Korea, one reading every 15 minutes for all of 2018.
# Code written with help from an AI tool, then run in Python (Miniconda / Jupyter)

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

BLUE, ORANGE, RED, INK, MUTED, GRID = "#257de0", "#f47230", "#ec4647", "#191919", "#666666", "#e6e6e6"

def style(ax, title):
    if title: ax.set_title(title, fontsize=14, color=INK, loc="left", pad=10)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=13)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

# ---------- 1. Load and clean ----------
df = pd.read_csv("Steel_industry_data.csv")
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
df = df.rename(columns={"Usage_kWh": "kWh",
                        "Lagging_Current_Reactive.Power_kVarh": "lag_kvarh",
                        "Leading_Current_Reactive_Power_kVarh": "lead_kvarh",
                        "Lagging_Current_Power_Factor": "lag_pf",
                        "Leading_Current_Power_Factor": "lead_pf"})
df["hour"] = df["NSM"] / 3600
df["weekend"] = (df["WeekStatus"] == "Weekend").astype(int)
print("Rows:", len(df), "| Columns:", df.shape[1], "| Missing:", int(df.isna().sum().sum()))
print("Period:", df["date"].min(), "to", df["date"].max())
print("Total energy used (MWh):", round(df["kWh"].sum() / 1000, 1))

# ---------- 2. Machine learning: Isolation Forest ----------
features = ["kWh", "lag_kvarh", "lead_kvarh", "lag_pf", "lead_pf", "hour", "weekend"]
model = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
df["anomaly"] = model.fit_predict(df[features]) == -1
an = df[df["anomaly"]]
print("Abnormal 15-min readings:", len(an), f"({len(an) / len(df):.1%})")
print("Avg kWh normal vs abnormal:", round(df.loc[~df.anomaly, "kWh"].mean(), 1), round(an["kWh"].mean(), 1))
print("Abnormal readings on weekends:", int(an["weekend"].sum()),
      "| at night (0-6h):", int((an["hour"] < 6).sum()))

# ---------- 3. Daily totals: days far from the normal level ----------
daily = df.set_index("date")["kWh"].resample("D").sum().to_frame("kWh")
daily = daily[daily.index.year == 2018]
daily["weekend"] = daily.index.day_of_week >= 5
grp = daily.groupby("weekend")["kWh"]
med = grp.transform("median")
mad = grp.transform(lambda s: (s - s.median()).abs().median())
daily["z"] = (daily["kWh"] - med) / (1.4826 * mad)
daily["abnormal"] = daily["z"].abs() > 3
print("Abnormal days:", int(daily["abnormal"].sum()))
print(daily[daily["abnormal"]].round(1).to_string())

# ---------- Graph 1: daily energy across 2018 ----------
fig, ax = plt.subplots(figsize=(7, 4.2), dpi=300)
ax.plot(daily.index, daily["kWh"] / 1000, color=BLUE, linewidth=1.6, label="Daily energy")
bad = daily[daily["abnormal"]]
ax.scatter(bad.index, bad["kWh"] / 1000, s=70, color=RED, edgecolor="white", linewidth=1.5,
           zorder=3, label=f"Abnormal day ({len(bad)})")
style(ax, "")
ax.set_ylabel("MWh per day", fontsize=14, color=MUTED)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.legend(frameon=False, fontsize=13, loc="upper right", ncol=2)
ax.set_ylim(0, daily["kWh"].max() / 1000 * 1.18)
fig.tight_layout(); fig.savefig("e1_daily.png"); plt.close(fig)

# ---------- Graph 2: typical daily load profile ----------
prof = df.groupby(["weekend", "hour"])["kWh"].mean().unstack(0)
fig, ax = plt.subplots(figsize=(7, 4.6), dpi=300)
ax.plot(prof.index, prof[0], color=BLUE, linewidth=2)
ax.plot(prof.index, prof[1], color=ORANGE, linewidth=2)
ax.text(prof.index[44], prof[0].iloc[44] + 3, "Weekday", color=INK, fontsize=14, fontweight="bold")
ax.text(prof.index[44], prof[1].iloc[44] + 3, "Weekend", color=INK, fontsize=14, fontweight="bold")
style(ax, "")
ax.set_xlabel("Hour of day", fontsize=14, color=MUTED)
ax.set_ylabel("kWh per 15 min", fontsize=14, color=MUTED)
ax.set_xticks(range(0, 25, 3)); ax.set_ylim(0)
fig.tight_layout(); fig.savefig("e2_profile.png"); plt.close(fig)

# ---------- Graph 3: Isolation Forest result ----------
fig, ax = plt.subplots(figsize=(7, 4.8), dpi=300)
norm = df[~df["anomaly"]]
ax.scatter(norm["hour"], norm["kWh"], s=6, color="#9dc8f7", alpha=0.5, linewidth=0, label="Normal")
ax.scatter(an["hour"], an["kWh"], s=26, color=RED, edgecolor="white", linewidth=0.6,
           label=f"Abnormal ({len(an)})")
style(ax, "")
ax.set_xlabel("Hour of day", fontsize=14, color=MUTED)
ax.set_ylabel("kWh per 15 min", fontsize=14, color=MUTED)
ax.set_xticks(range(0, 25, 3))
ax.legend(frameon=False, fontsize=13, loc="upper left", markerscale=1.5)
fig.tight_layout(); fig.savefig("e3_isoforest.png"); plt.close(fig)

# ---------- Graph 4: abnormal readings per month ----------
by_month = an.groupby(an["date"].dt.month).size().reindex(range(1, 13), fill_value=0)
fig, ax = plt.subplots(figsize=(7, 4.0), dpi=300)
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ax.bar(months, by_month.values, color=RED, width=0.7, edgecolor="white", linewidth=2)
for i, v in enumerate(by_month.values):
    if v == by_month.max():
        ax.text(i, v + 1, str(v), ha="center", fontsize=12, color=INK, fontweight="bold")
style(ax, "")
ax.set_ylabel("Count", fontsize=14, color=MUTED)
ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig("e4_months.png"); plt.close(fig)
print("By month:", by_month.to_dict())
print("Saved 4 graphs.")


