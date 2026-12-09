"""
Synthetic generator for CC_GENERAL.csv
--------------------------------------
The original Kaggle file (arjunbhasin2013/ccdata) was not available offline, so this script
creates a *schema-identical* dataset (8,950 rows, 18 columns, same column names, same value
ranges, 1 missing CREDIT_LIMIT, 313 missing MINIMUM_PAYMENTS, ~85% TENURE == 12, ~23% customers
with PURCHASES == 0, heavy right-skew, a few extreme outliers) built from 7 latent behavioural groups.
If you have the real Kaggle file, simply drop it in place of CC_GENERAL.csv.
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
N = 8950

# ---- latent groups: share, and behavioural parameters -------------------------------------------
G = {
 # name : share, p_zero_purchase, purchase(median,sigma), oneoff_share(a,b), balance(median,sigma),
 #        limit(median,sigma), cash(prob, median, sigma), prc_full(a,b), pf(a,b), bf, pay(a,b,c), ticket
 "cash":   dict(sh=.16, pz=.80, P=(450,1.0),  os=(2,2),   B=(2800,.65), L=(4800,.50), C=(.97,2600,.85), F=(.3,6),  pf=(2,3),   a=.9,  b=.45, c=.12, tk=110),
 "dorm":   dict(sh=.10, pz=.97, P=(120,1.0),  os=(2,2),   B=(180,1.0),  L=(2600,.55), C=(.08,400,.8),   F=(.2,12), pf=(1,6),   a=.6,  b=.5,  c=.35, tk=60),
 "trans":  dict(sh=.27, pz=.00, P=(850,.85),  os=(2,3),   B=(260,.85),  L=(3800,.50), C=(.00,0,.5),     F=(5,1.4), pf=(5,1.5), a=1.05,b=0,   c=.5,  tk=95),
 "inst":   dict(sh=.16, pz=.00, P=(650,.85),  os=(1,5),   B=(900,.80),  L=(3300,.50), C=(.05,500,.7),   F=(.5,5),  pf=(4,2),   a=.85, b=.5,  c=.22, tk=140),
 "prem":   dict(sh=.09, pz=.00, P=(4800,.75), os=(4,2),   B=(1900,.70), L=(12500,.35),C=(.12,1500,.8),  F=(1.2,2), pf=(6,1.2), a=1.0, b=.5,  c=.30, tk=260),
 "prev":   dict(sh=.12, pz=.10, P=(700,.9),   os=(2,2),   B=(5200,.45), L=(9500,.35), C=(.60,2200,.8),  F=(.15,9), pf=(2.5,3), a=.75, b=.45, c=.17, tk=130),
 "light":  dict(sh=.10, pz=.02, P=(160,.9),   os=(2,2),   B=(520,.85),  L=(2500,.50), C=(.10,400,.7),   F=(.3,5),  pf=(1.2,5), a=.9,  b=.5,  c=.30, tk=70),
}
names = list(G); shares = np.array([G[k]["sh"] for k in names]); shares /= shares.sum()
grp = rng.choice(len(names), size=N, p=shares)

tenure_vals = np.array([12, 11, 10, 9, 8, 7, 6]); tenure_p = np.array([7584, 365, 236, 175, 196, 190, 204], float); tenure_p /= tenure_p.sum()
tenure = rng.choice(tenure_vals, size=N, p=tenure_p)

cols = {k: np.zeros(N) for k in ["BALANCE","BALANCE_FREQUENCY","PURCHASES","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES","CASH_ADVANCE",
        "PURCHASES_FREQUENCY","ONEOFF_PURCHASES_FREQUENCY","PURCHASES_INSTALLMENTS_FREQUENCY","CASH_ADVANCE_FREQUENCY","CASH_ADVANCE_TRX",
        "PURCHASES_TRX","CREDIT_LIMIT","PAYMENTS","MINIMUM_PAYMENTS","PRC_FULL_PAYMENT"]}

ln = lambda med, sig, n: rng.lognormal(np.log(med), sig, n)

for gi, name in enumerate(names):
    p = G[name]; idx = np.where(grp == gi)[0]; n = len(idx); t = tenure[idx]
    # purchases
    P = ln(*p["P"], n); P[rng.random(n) < p["pz"]] = 0
    os_ = rng.beta(*p["os"], n); one = P * os_; ins = P - one
    # keep a few pure one-off / pure instalment buyers
    r = rng.random(n); one[r < .10] = P[r < .10]; ins[r < .10] = 0
    ins[(r >= .10) & (r < .18)] = P[(r >= .10) & (r < .18)]; one[(r >= .10) & (r < .18)] = 0
    if name == "inst":
        m = rng.random(n) < .55; ins[m] = P[m] * rng.uniform(.6, 1, m.sum()); one[m] = P[m] - ins[m]
    # frequencies = active months / tenure
    pf = rng.beta(*p["pf"], n); pf[P == 0] = 0
    act = np.clip(np.round(pf * t), 0, t); act[(P > 0) & (act == 0)] = 1
    pfreq = act / t
    ofreq = np.where(one > 0, np.clip(np.round(act * rng.uniform(.3, 1, n)), 1, None) / t, 0)
    ifreq = np.where(ins > 0, np.clip(np.round(act * rng.uniform(.3, 1, n)), 1, None) / t, 0)
    ofreq = np.minimum(ofreq, pfreq); ifreq = np.minimum(ifreq, pfreq)
    ptrx = np.where(P > 0, np.maximum(1, np.round(P / ln(p["tk"], .55, n))), 0)
    # cash advance
    has_c = rng.random(n) < p["C"][0]
    C = np.where(has_c, ln(p["C"][1] if p["C"][1] > 0 else 1, p["C"][2], n), 0)
    cf = np.where(has_c, np.clip(rng.beta(1.6, 2.2, n) * (1.8 if name == "cash" else 1.0), .08, 1.5), 0)
    cf = np.round(cf * 12) / 12
    ctrx = np.where(C > 0, np.maximum(1, np.round(C / ln(330, .6, n))), 0)
    # limit, balance
    L = np.clip(np.round(ln(p["L"][0] * .82, p["L"][1], n) / 50) * 50, 200, 30000)
    B = ln(*p["B"], n); B = np.minimum(B, L * rng.uniform(.85, 1.25, n))
    # payments, minimum payments
    Pay = .9 * (p["a"] * P + p["b"] * C + p["c"] * B) * rng.lognormal(0, .45, n)
    zero_pay = rng.random(n) < (.10 if name in ("dorm", "light") else .015)
    Pay[zero_pay] = rng.uniform(0, 8, zero_pay.sum())
    MinP = (.34 * B + 80) * rng.lognormal(0, .85, n)
    if name == "trans": MinP *= .5
    # full payment
    F = rng.beta(*p["F"], n)
    if name in ("inst", "prem", "light"): F[rng.random(n) < .45] = 0
    if name == "trans": F[rng.random(n) < .12] = 1.0
    if name == "trans": F = F * .8
    if name in ("cash", "prev", "dorm"): F[rng.random(n) < .65] = 0
    # balance frequency
    bf = np.where(rng.random(n) < (.45 if name in ("dorm", "light") else .78), 1.0, rng.beta(4, 1.3, n))
    if name == "dorm": bf = np.where(rng.random(n) < .25, rng.uniform(0, .5, n), bf)
    for k, v in zip(["BALANCE","BALANCE_FREQUENCY","PURCHASES","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES","CASH_ADVANCE","PURCHASES_FREQUENCY",
                     "ONEOFF_PURCHASES_FREQUENCY","PURCHASES_INSTALLMENTS_FREQUENCY","CASH_ADVANCE_FREQUENCY","CASH_ADVANCE_TRX","PURCHASES_TRX",
                     "CREDIT_LIMIT","PAYMENTS","MINIMUM_PAYMENTS","PRC_FULL_PAYMENT"],
                    [B, bf, P, one, ins, C, pfreq, ofreq, ifreq, cf, ctrx, ptrx, L, Pay, MinP, F]):
        cols[k][idx] = v

df = pd.DataFrame(cols)
df.insert(0, "CUST_ID", ["C" + str(10001 + i + int(i * 0.02)) for i in range(N)])
df["TENURE"] = tenure

# ---- hard bounds copied from the real dataset -----------------------------------------------------
clip = {"BALANCE":19043.14, "PURCHASES":49039.57, "ONEOFF_PURCHASES":40761.25, "INSTALLMENTS_PURCHASES":22500.0,
        "CASH_ADVANCE":47137.21, "PAYMENTS":50721.48, "MINIMUM_PAYMENTS":76406.21, "CREDIT_LIMIT":30000.0}
for k, v in clip.items(): df[k] = df[k].clip(upper=v)
df["ONEOFF_PURCHASES"] = np.minimum(df["ONEOFF_PURCHASES"], df["PURCHASES"])
df["INSTALLMENTS_PURCHASES"] = (df["PURCHASES"] - df["ONEOFF_PURCHASES"]).clip(upper=22500.0)
df["PURCHASES"] = df["ONEOFF_PURCHASES"] + df["INSTALLMENTS_PURCHASES"]
# a few paper-thin edge cases that exist in real data (zero balance, zero payments)
z = rng.choice(df.index[df.PURCHASES == 0], 90, replace=False)
df.loc[z[:45], "BALANCE"] = np.round(rng.uniform(0, 3, 45), 6)
df.loc[z, "PAYMENTS"] = np.round(rng.uniform(0, 12, 90), 2)
# a handful of extreme "whales" (real data has them)
whale = rng.choice(df.index[df.CREDIT_LIMIT >= 9000], 6, replace=False)
df.loc[whale[0], ["PURCHASES","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES","PURCHASES_TRX"]] = [49039.57, 40761.25, 8278.32, 358]
df.loc[whale[1], ["PAYMENTS"]] = [50721.48]
df.loc[whale[2], ["BALANCE", "CREDIT_LIMIT"]] = [19043.14, 19600.0]
df.loc[whale[3], ["PURCHASES","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES"]] = [38000.0, 27500.0, 10500.0]
cw = rng.choice(df.index[df.CASH_ADVANCE > 3000], 2, replace=False)
df.loc[cw[0], ["CASH_ADVANCE","CASH_ADVANCE_FREQUENCY","CASH_ADVANCE_TRX"]] = [47137.21, 1.0, 123]
df.loc[cw[1], ["CASH_ADVANCE"]] = [29282.11]

df["INSTALLMENTS_PURCHASES"] = (df["PURCHASES"] - df["ONEOFF_PURCHASES"]).clip(lower=0, upper=22500.0)
df["PURCHASES"] = df["ONEOFF_PURCHASES"] + df["INSTALLMENTS_PURCHASES"]
df["PURCHASES_TRX"] = df["PURCHASES_TRX"].clip(upper=358)
df["ONEOFF_PURCHASES"] = df["ONEOFF_PURCHASES"].clip(upper=40761.25)

# ---- missing values exactly like the real file ----------------------------------------------------
cand = df.sort_values("PAYMENTS").index[:600]
miss = rng.choice(cand, 313, replace=False)
df.loc[miss, "MINIMUM_PAYMENTS"] = np.nan
df.loc[rng.choice(df.index[df.CREDIT_LIMIT < 2500], 1), "CREDIT_LIMIT"] = np.nan
df.loc[df.MINIMUM_PAYMENTS.notna(), "MINIMUM_PAYMENTS"] = df.loc[df.MINIMUM_PAYMENTS.notna(), "MINIMUM_PAYMENTS"].clip(lower=0.019163)

# ---- rounding / dtypes ----------------------------------------------------------------------------
for c in ["BALANCE","PURCHASES","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES","CASH_ADVANCE","PAYMENTS","MINIMUM_PAYMENTS"]:
    df[c] = df[c].round(6)
for c in ["BALANCE_FREQUENCY","PURCHASES_FREQUENCY","ONEOFF_PURCHASES_FREQUENCY","PURCHASES_INSTALLMENTS_FREQUENCY","CASH_ADVANCE_FREQUENCY","PRC_FULL_PAYMENT"]:
    df[c] = df[c].round(6)
for c in ["CASH_ADVANCE_TRX","PURCHASES_TRX","TENURE"]:
    df[c] = df[c].astype(int)

order = ["CUST_ID","BALANCE","BALANCE_FREQUENCY","PURCHASES","ONEOFF_PURCHASES","INSTALLMENTS_PURCHASES","CASH_ADVANCE","PURCHASES_FREQUENCY",
         "ONEOFF_PURCHASES_FREQUENCY","PURCHASES_INSTALLMENTS_FREQUENCY","CASH_ADVANCE_FREQUENCY","CASH_ADVANCE_TRX","PURCHASES_TRX",
         "CREDIT_LIMIT","PAYMENTS","MINIMUM_PAYMENTS","PRC_FULL_PAYMENT","TENURE"]
df = df[order]
df.to_csv("CC_GENERAL.csv", index=False)
print(df.shape); print(df.isna().sum()[df.isna().sum() > 0])
