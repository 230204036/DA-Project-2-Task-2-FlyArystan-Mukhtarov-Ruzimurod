# %% [markdown]
# # FlyArystan: do delays chain from one flight to the next?
# Project 2, Task 2 | Mukhtarov Ruzimurod
#
# **Problem:** delayed flights cause passenger complaints, regulator fines and court losses, even though on-time performance rose to 84% in summer 2026.
# **Bottleneck:** ground turnaround of the same aircraft between two flights.
# **Data:** `data_raw.csv` is SIMULATED (see `simulate_raw.py`) on real anchors (OTP 84% / 83% / 81%, OTP = departure no more than 15 min late). Sources are in `sources_anchors.csv`.
#
# Hypotheses, written before running and not changed afterwards:
# - **A** H0: mean departure delay is the same after an on-time and after a late previous arrival. H1: longer after a late arrival. (Welch t-test)
# - **B** H0: share of departures delayed >15 min is the same for 30-35 min and 45-60 min scheduled turnaround. H1: larger share with the short turnaround. (chi-square)
# - **C (control)** H0: mean departure delay is the same on weekdays and weekends. No effect was built in. (Welch t-test)

# %%
import pandas as pd, numpy as np
from scipy import stats
raw = pd.read_csv('data_raw.csv')
print('RAW rows:', len(raw), '| columns:', raw.shape[1])
raw.head()

# %% [markdown]
# ## 1. Cleaning (raw to clean)

# %%
df = raw.copy()
# 1 duplicates
n0 = len(df); df = df.drop_duplicates()
print('1. exact duplicate rows removed:', n0 - len(df), '| duplicated flight_id left:', df.flight_id.duplicated().sum())
# 2 types
df['date'] = pd.to_datetime(df.date); df['sched_dep_time'] = pd.to_datetime(df.sched_dep_time)
df['status'] = df.status.str.upper().str.strip()
for c in ['dep_delay_min','arr_delay_min','prev_arr_delay_min']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
# 3 missing code -999
m999 = df.dep_delay_min == -999
print('2. dep_delay = -999 (logging failure) rows dropped:', int(m999.sum()), '(cannot be repaired; 0.2% of rows, random, low bias risk)')
df = df[~m999]
# 4 rollover errors (+1440 min = 24 h)
roll = df.dep_delay_min > 1000
fixable = roll & ((df.arr_delay_min - (df.dep_delay_min - 1440)).abs() <= 30)
df.loc[fixable, 'dep_delay_min'] -= 1440
print('3. date-rollover errors (+1440 min) found:', int(roll.sum()), '| repaired using arrival delay as a check:', int(fixable.sum()))
df = df[~(df.dep_delay_min > 1000)]
# 5 outliers
op = df[df.status == 'OPERATED']
print('4. delays over 180 min:', int((op.dep_delay_min > 180).sum()), 'flights (%.2f%%), max = %.0f min -> KEPT (real long delays exist; FlightStats shows up to 634 min). Rank test used as a check.' % (100*(op.dep_delay_min > 180).mean(), op.dep_delay_min.max()))
print('   impossible values left (delay < -30 or > 1000):', int(((op.dep_delay_min < -30) | (op.dep_delay_min > 1000)).sum()))
# 6 derived columns
df['weekday'] = df.date.dt.day_name(); df['is_weekend'] = df.date.dt.dayofweek >= 5
df['month'] = df.date.dt.month
df['daypart'] = pd.cut(df.dep_hour, [-1, 11, 16, 24], labels=['morning','day','evening'])
df['delayed_15'] = np.where(df.status == 'OPERATED', (df.dep_delay_min > 15).astype(float), np.nan)
df['prev_late'] = np.where(df.prev_arr_delay_min.notna(), (df.prev_arr_delay_min > 15).astype(float), np.nan)
df['turnaround_group'] = pd.cut(df.sched_turnaround_min, [0, 35, 40, 100], labels=['short_30-35','medium_40','long_45-60'])
df = df.sort_values(['date','aircraft_id','rotation_no']).reset_index(drop=True)
df.to_csv('data_clean.csv', index=False)
print('CLEAN rows:', len(df), '| columns:', df.shape[1], '| cancelled flights kept, excluded from delay tests:', int((df.status == 'CANCELLED').sum()))

# %% [markdown]
# ## 2. Check: does the simulated data match the real on-time numbers?

# %%
op = df[df.status == 'OPERATED']
otp = lambda x: 100*(x.dep_delay_min <= 15).mean()
print('Jun-Aug 2026: simulated %.1f%% | real 84%%' % otp(op[op.month.isin([6,7,8])]))
print('Jun-Jul 2026: simulated %.1f%% | real 83%%' % otp(op[op.month.isin([6,7])]))
print('Jan-Aug 2026: simulated %.1f%% | real 81%%' % otp(op))

# %% [markdown]
# ## 3. Test A: delay propagation (Welch t-test)

# %%
nf = op[op.rotation_no > 1].copy()          # flights that have a previous flight
a0 = nf[nf.prev_late == 0].dep_delay_min; a1 = nf[nf.prev_late == 1].dep_delay_min
t, p = stats.ttest_ind(a1, a0, equal_var=False)
diff = a1.mean() - a0.mean(); se = np.sqrt(a1.var()/len(a1) + a0.var()/len(a0))
mw = stats.mannwhitneyu(a1, a0, alternative='two-sided')
print('n =', len(nf))
print('previous flight on time: n=%d, mean departure delay %.1f min' % (len(a0), a0.mean()))
print('previous flight late:    n=%d, mean departure delay %.1f min' % (len(a1), a1.mean()))
print('difference = +%.1f min (95%% CI %.1f to %.1f) | Welch t = %.1f | p = %.2e | Mann-Whitney p = %.2e' % (diff, diff-1.96*se, diff+1.96*se, t, p, mw.pvalue))
print('decision: H0', 'REJECTED' if p < 0.05 else 'NOT rejected')

# %% [markdown]
# ## 4. Test B: short vs long scheduled turnaround (chi-square)

# %%
b = nf[nf.turnaround_group.isin(['short_30-35','long_45-60'])]
ct = pd.crosstab(b.turnaround_group.astype(str), b.delayed_15)
chi2, p2, dof, _ = stats.chi2_contingency(ct)
sh = b.groupby(b.turnaround_group.astype(str)).delayed_15.agg(['mean','size'])
print('short (30-35 min): n=%d, delayed >15 min: %.1f%%' % (sh.loc['short_30-35','size'], 100*sh.loc['short_30-35','mean']))
print('long (45-60 min):  n=%d, delayed >15 min: %.1f%%' % (sh.loc['long_45-60','size'], 100*sh.loc['long_45-60','mean']))
print('chi-square = %.1f (df=%d) | p = %.2e | decision: H0 %s' % (chi2, dof, p2, 'REJECTED' if p2 < 0.05 else 'NOT rejected'))
cell = b.groupby(['prev_late', b.turnaround_group.astype(str)]).delayed_15.agg(['mean','size'])
print('\nShare delayed >15 min by previous-flight status and turnaround group:')
print(cell.assign(mean=(100*cell['mean']).round(1)).to_string())

# %% [markdown]
# ## 5. Test C: control test, weekday vs weekend (no effect built in)

# %%
w0 = op[~op.is_weekend].dep_delay_min; w1 = op[op.is_weekend].dep_delay_min
t3, p3 = stats.ttest_ind(w1, w0, equal_var=False)
print('weekday mean %.1f min (n=%d) | weekend mean %.1f min (n=%d) | diff %.2f min | Welch t = %.2f | p = %.3f | decision: H0 %s' % (w0.mean(), len(w0), w1.mean(), len(w1), w1.mean()-w0.mean(), t3, p3, 'REJECTED' if p3 < 0.05 else 'NOT rejected'))
print('\nRobustness checks (added to explain the result, not to replace the planned test):')
print(' Mann-Whitney p = %.2f | share delayed >15 min: weekday %.1f%% vs weekend %.1f%% (chi-square p = %.2f)' % (
    stats.mannwhitneyu(w1, w0).pvalue, 100*op[~op.is_weekend].delayed_15.mean(), 100*op[op.is_weekend].delayed_15.mean(),
    stats.chi2_contingency(pd.crosstab(op.is_weekend, op.delayed_15))[1]))
w0t, w1t = w0[w0 <= 180], w1[w1 <= 180]
print(' Welch t-test without delays over 180 min: diff %.2f min, p = %.2f' % (w1t.mean()-w0t.mean(), stats.ttest_ind(w1t, w0t, equal_var=False).pvalue))
print(' -> the t-test result comes from a few extreme multi-flight delay chains on two weekend days (22 Feb, 28 Mar); not treated as a real difference.')

# %% [markdown]
# ## 6. Where the delay builds up

# %%
late = op[op.delayed_15 == 1]
print('Of late departures that had a previous flight, %.1f%% followed a late arrival.' % (100*(late.prev_late == 1).sum()/late.prev_late.notna().sum()))
print('\nShare of departures delayed >15 min by flight number of the day:')
print((100*op.groupby('rotation_no').delayed_15.mean()).round(1).to_string())

# %%
import matplotlib.pyplot as plt
c = cell['mean'].unstack(0)
fig, ax = plt.subplots(figsize=(5.2, 2.6), dpi=200)
labels = ['Short turnaround\n(30-35 min)', 'Long turnaround\n(45-60 min)']
x = np.arange(2); w = 0.36
v0 = [c.loc['short_30-35', 0.0], c.loc['long_45-60', 0.0]]; v1 = [c.loc['short_30-35', 1.0], c.loc['long_45-60', 1.0]]
b0 = ax.bar(x - w/2, [100*v for v in v0], w, label='previous flight on time', color='#8aa6c1')
b1 = ax.bar(x + w/2, [100*v for v in v1], w, label='previous flight late (>15 min)', color='#c0504d')
for bars in (b0, b1):
    for r in bars: ax.text(r.get_x()+r.get_width()/2, r.get_height()+1, '%.0f%%' % r.get_height(), ha='center', fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel('% departures delayed >15 min', fontsize=7)
ax.tick_params(axis='y', labelsize=7); ax.legend(fontsize=6.5, frameon=False); ax.spines[['top','right']].set_visible(False)
ax.set_title('Delays chain from one flight to the next (simulated data)', fontsize=8)
plt.tight_layout(); plt.savefig('fig_bottleneck.png'); plt.show()

# %% [markdown]
# ## Conclusion
# - **A:** H0 rejected. A late previous arrival adds about 24 min to the next departure.
# - **B:** H0 rejected. Short turnarounds have more late departures, and the gap sits after late arrivals.
# - **C:** the t-test rejects H0 (p = 0.001), but the rank test and the late share say no difference. Two extreme days drive it, so it is not counted as a real effect.
# - **Limit:** the data is simulated and the delay chain is built into the generator. The tests show the effect size under these assumptions, not FlyArystan's real behaviour. Confirm with real flight logs.
