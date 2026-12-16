"""
Step 1. Simulate FlyArystan-style flight-level data (Jan 1 - Aug 31 2026) and write data_raw.csv.

REAL anchors (see sources_anchors.csv):
  * OTP summer 2026 (Jun-Aug) = 84%, Jun and Jul = 83%, Jan-Aug 2026 = 81%  (DKNews.kz, BES.media / Eurocontrol)
  * OTP definition: departed no more than 15 min after schedule  (same sources)
  * Per-flight FlightStats pages: share of delayed flights ~ 10-20%, average delay of DELAYED flights 10-115 min,
    heavy right tail (max 634 min)
ASSUMPTIONS (not real data, chosen by the analyst, written down so anyone can change them):
  fleet size, hub split, block times, scheduled turnaround options, minimum turnaround (25 min),
  delay-size distribution, cancellation rate 1%.
Mechanism (standard "reactionary delay" logic):
  dep_delay = max( own delay ,  previous arrival delay - (scheduled turnaround - 25 min) )
The monthly share of "own" (independent) delays is CALIBRATED so that the simulated monthly OTP matches the real anchor.
"""
import numpy as np, pandas as pd, datetime as dt
SEED = 2026
rng = np.random.default_rng(SEED)

# ---- assumptions -------------------------------------------------------------------------------
N_ALA, N_NQZ = 12, 8                      # aircraft based in Almaty / Astana (ASSUMPTION)
SPOKES = {                                 # hub: {spoke: assumed scheduled block minutes}
    'ALA': {'CIT': 95, 'KGF': 100, 'KSN': 150, 'URA': 195, 'SCO': 180},
    'NQZ': {'SCO': 150, 'TAS': 105, 'KUT': 250, 'BUS': 270},
}
TURN_OPTIONS = [30, 35, 40, 45, 60]
TURN_P       = [0.15, 0.25, 0.25, 0.20, 0.15]
MIN_TURN = 25                              # physical minimum ground time (ASSUMPTION)
CANCEL_P = 0.01
OTP_TARGET = {1:.76, 2:.77, 3:.80, 4:.81, 5:.82, 6:.83, 7:.83, 8:.86}   # calibrated to 79.2% Jan-May, 84% summer, 81% Jan-Aug

# ---- build static schedule ---------------------------------------------------------------------
aircraft = [(f'AC{i+1:02d}', 'ALA') for i in range(N_ALA)] + [(f'AC{N_ALA+i+1:02d}', 'NQZ') for i in range(N_NQZ)]
rows = []
for d in pd.date_range('2026-01-01', '2026-08-31'):
    for ac, hub in aircraft:
        spokes = list(SPOKES[hub]); spoke = rng.choice(spokes)
        block = SPOKES[hub][spoke]
        n_round = 2 if block > 150 else rng.choice([2, 3], p=[.4, .6])
        t = 6*60 + int(rng.integers(0, 90))            # first scheduled departure, minutes after midnight
        leg_no = 0
        for r in range(n_round):
            for direction in (0, 1):
                turn = np.nan if leg_no == 0 else int(rng.choice(TURN_OPTIONS, p=TURN_P))
                if leg_no > 0: t += turn
                if t + block > 23*60 + 30: break
                o, de = (hub, spoke) if direction == 0 else (spoke, hub)
                rows.append(dict(date=d, aircraft_id=ac, hub=hub, origin=o, dest=de, route=f'{hub}-{spoke}',
                                 rotation_no=leg_no+1, sched_dep_min=t, sched_block_min=block, sched_turnaround_min=turn))
                t += block; leg_no += 1
            else:
                continue
            break
S = pd.DataFrame(rows)
n = len(S)
# pre-drawn random numbers (common random numbers => calibration is stable)
S['u_ind']   = rng.random(n)
S['z_mag']   = rng.standard_normal(n)
S['jit']     = rng.exponential(3.0, n) - 3.0
S['arr_noise'] = rng.normal(-3, 6, n)
S['u_cnl']   = rng.random(n)
S['month']   = S.date.dt.month

def run(S, p_by_month):
    dep = np.full(len(S), np.nan); arr = np.full(len(S), np.nan); prev = np.full(len(S), np.nan)
    cnl = (S.u_cnl.values < CANCEL_P)
    own = np.where(S.u_ind.values < S.month.map(p_by_month).values,
                   16 + np.exp(np.log(15) + 1.0*S.z_mag.values), 0.0)   # own delay: 16 + lognormal(median 15, sigma 1)
    key = (S.date.astype('int64').astype(str) + S.aircraft_id).values
    last_key = None; prev_arr = 0.0
    turn = S.sched_turnaround_min.values; jit = S.jit.values; an = S.arr_noise.values
    for i in range(len(S)):
        if key[i] != last_key: last_key = key[i]; prev_arr = np.nan
        if not np.isnan(turn[i]):
            prev[i] = prev_arr
        if cnl[i]:
            prev_arr = 0.0; continue
        pa = 0.0 if np.isnan(prev_arr) else prev_arr
        slack = 0.0 if np.isnan(turn[i]) else turn[i] - MIN_TURN
        react = max(0.0, pa - slack)
        d = max(jit[i] + own[i], react + jit[i])
        dep[i] = d; arr[i] = max(-15.0, d + an[i]); prev_arr = arr[i]
    return dep, arr, prev, cnl

# ---- calibrate monthly share of independent delays to the real OTP anchors -----------------------
p_by_month = {m: 0.10 for m in range(1, 9)}
for m in range(1, 9):
    lo, hi = 0.0, 0.6
    sub_mask = (S.month == m).values
    for _ in range(18):
        mid = (lo+hi)/2; p_by_month[m] = mid
        dep, arr, prev, cnl = run(S[sub_mask].reset_index(drop=True), p_by_month)
        otp = np.mean(dep[~cnl] <= 15)
        if otp > OTP_TARGET[m]: lo = mid
        else: hi = mid
print('calibrated independent-delay probability by month:', {k: round(v, 3) for k, v in p_by_month.items()})
dep, arr, prev, cnl = run(S, p_by_month)

# ---- assemble the flight table ------------------------------------------------------------------
T = S[['date','aircraft_id','hub','origin','dest','route','rotation_no','sched_dep_min','sched_block_min','sched_turnaround_min']].copy()
T['flight_id'] = ['AYN-' + d.strftime('%Y%m%d') + f'-{a}-{r}' for d, a, r in zip(T.date, T.aircraft_id, T.rotation_no)]
T['sched_dep_time'] = [pd.Timestamp(d) + pd.Timedelta(minutes=int(m)) for d, m in zip(T.date, T.sched_dep_min)]
T['dep_hour'] = (T.sched_dep_min // 60).astype(int)
T['prev_arr_delay_min'] = prev
T['dep_delay_min'] = np.round(dep, 1)
T['arr_delay_min'] = np.round(arr, 1)
T['status'] = np.where(cnl, 'CANCELLED', 'OPERATED')
T = T[['flight_id','date','sched_dep_time','dep_hour','aircraft_id','hub','origin','dest','route','rotation_no',
       'sched_block_min','sched_turnaround_min','prev_arr_delay_min','dep_delay_min','arr_delay_min','status']]
T['prev_arr_delay_min'] = T.prev_arr_delay_min.round(1)

# ---- inject realistic export defects (so cleaning has something to do; all seeded) ----------------
R = T.copy()
R['date'] = R.date.dt.strftime('%Y-%m-%d')
R['sched_dep_time'] = R.sched_dep_time.dt.strftime('%Y-%m-%d %H:%M')
R['dep_delay_min'] = R.dep_delay_min.astype(object); R['arr_delay_min'] = R.arr_delay_min.astype(object)
idx = rng.choice(R.index[R.status == 'OPERATED'], 40, replace=False)
R.loc[idx, 'dep_delay_min'] = -999                       # logging failure code
idx2 = rng.choice(R.index[R.status == 'OPERATED'], 12, replace=False)
R.loc[idx2, 'dep_delay_min'] = R.loc[idx2, 'dep_delay_min'].astype(float) + 1440   # date-rollover error
R['status'] = R.status.map(lambda s: s if rng.random() > 0.15 else s.lower())          # inconsistent case
dups = R.sample(int(0.004*len(R)), random_state=SEED)
R = pd.concat([R, dups]).sample(frac=1, random_state=SEED).reset_index(drop=True)
R.to_csv('data_raw.csv', index=False)
print('raw rows', len(R), ' unique flights', T.shape[0], ' injected: 40 missing(-999), 12 rollover(+1440), %d duplicates' % len(dups))
