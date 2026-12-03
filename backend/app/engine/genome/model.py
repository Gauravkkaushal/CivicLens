"""Genome generation, utility assembly and per-agent explanation.

Part of the agent genome; see ``app/engine/genome/__init__.py`` and docs/GENOME.md.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from .space import AK, ATTRS, CATEGORIES, CHANNELS, CI, COLS, CORR, DEFAULT_HOURS, FEATURES, FI, GENOME_SIZE, LAT, MODES, MODE_BASE_SHARES, NL, _CAT_ROLE, _MIX, _REL, _SEG_INCOME
from .registry import KI, REG, _GEN

# ---------------------------------------------------------------- loading matrix
def _loading_matrix() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Lm = np.zeros((len(COLS), len(_GEN)))
    mu = np.zeros(len(_GEN))
    sd = np.zeros(len(_GEN))
    for c, gi in enumerate(_GEN):
        p = REG[gi]
        mu[c], sd[c] = p.mu, p.sd
        for col, coef in p.loads:
            Lm[CI[col], c] += coef
    return Lm, mu, sd


_LM, _MU, _SD = _loading_matrix()


def _transform(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for c, gi in enumerate(_GEN):
        p = REG[gi]
        if p.tr == "sig":
            out[:, c] = p.lo + (p.hi - p.lo) / (1 + np.exp(-x[:, c]))
        elif p.tr == "logn":
            out[:, c] = np.clip(p.lo * np.exp(x[:, c]), p.lo * 0.15, p.hi)
        else:
            out[:, c] = p.lo + p.hi * x[:, c]
    return out


# ---------------------------------------------------------------- business features
def parse_hours(text: str | None) -> tuple[float, float] | None:
    """Parse '6am–10pm' / '06:00-22:00' / '24x7'. Returns (open, close) hours or None."""
    if not text:
        return None
    t = text.lower().replace("–", "-").replace("—", "-").replace(" to ", "-")
    if "24" in t and ("7" in t or "hour" in t):
        return (0.0, 24.0)
    m = re.findall(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", t)
    if len(m) < 2:
        return None

    def conv(h, mi, ap):
        h = int(h) % 24
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        return h + (int(mi) / 60 if mi else 0)

    a, b = conv(*m[0]), conv(*m[1])
    if b <= a:
        b += 12 if b + 12 > a and not m[1][2] else 24
    return (a, min(b, 24.0))


POSITION_ATTRS = {
    "Better service": {"staff": .2, "wait": .15, "personal": .15, "guidance": .1},
    "Premium experience": {"ambience": .25, "brand": .1, "comfort": .2, "amenities": .2, "ac": .15, "core_quality": .1},
    "Greater convenience": {"parking": .15, "speed": .2, "booking": .2, "delivery": .15, "wait": .1},
    "More specialised offering": {"expertise": .25, "core_quality": .15, "guidance": .15},
    "Extended operating hours": {"punctual": .1},
    "Better accessibility": {"step_free": .3, "safety": .1, "women_friendly": .1},
    "Lower price": {"portion": .1},
}


def business_features(arch_key: str, biz, comps, ref_price: float, quality_default: float, profile: dict | None,
                      awareness_target: float, offer: dict | None = None) -> tuple[np.ndarray, dict]:
    """Feature matrix F (J x len(FEATURES)) and per-business hour masks. Returns (F, meta)."""
    J = 1 + len(comps)
    F = np.zeros((J, len(FEATURES)))
    F[:, FI["inside"]] = 1.0
    F[0, FI["is_new"]] = 1.0
    F[1:, FI["established"]] = 1.0
    F[1:, FI["has_reviews"]] = 1.0  # assumption: incumbents have a review history; OSM does not say
    prices = np.array([biz.price] + [c.price if c.price else ref_price for c in comps], float)
    qual = np.array([biz.quality] + [c.quality if c.quality is not None else quality_default for c in comps], float)
    rel = prices / max(ref_price, 1e-9)
    F[:, FI["price_rel"]] = np.log(rel)
    F[:, FI["quality_c"]] = qual - 0.5
    F[:, FI["premium"]] = np.clip(rel - 1.0, 0, 2)
    F[:, FI["budget"]] = np.clip(1.0 - rel, 0, 1)
    F[0, FI["marketing"]] = awareness_target - 0.5
    attrs = np.repeat((qual - 0.5)[:, None], len(ATTRS), axis=1)
    sources = {"you": "derived from your positioning and quality score", "competitors": "assumed equal to competitor quality (unknown attributes)"}
    pos = (profile or {}).get("positioning") or []
    for lbl in pos:
        for a, d in POSITION_ATTRS.get(lbl, {}).items():
            attrs[0, AK[a]] += d
    for a, v in ((offer or {}).get("attributes") or {}).items():
        if a in AK and v is not None:
            attrs[0, AK[a]] = float(v) - 0.5
            sources["you"] = "your entered attributes, positioning elsewhere"
    F[:, len(FEATURES) - len(ATTRS):] = np.clip(attrs, -0.5, 0.5)
    dflt = DEFAULT_HOURS[arch_key]
    your = None
    if offer and offer.get("open_hour") is not None and offer.get("close_hour") is not None:
        your = (float(offer["open_hour"]), float(offer["close_hour"]))
    if your is None:
        your = parse_hours((profile or {}).get("operating_hours"))
    hours_src = "your stated hours" if your else "category default (assumption)"
    your = your or dflt
    hours = [your] + [dflt] * (J - 1)
    weekend = [True] * J
    if offer and offer.get("weekend_open") is False:
        weekend[0] = False
    mask = np.zeros((J, 24))
    for j, (o, c) in enumerate(hours):
        spans = [(o, c)] if c > o else [(o, 24.0), (0.0, c)]  # overnight hours wrap past midnight
        for h in range(24):
            mask[j, h] = sum(max(0.0, min(h + 1, b) - max(h, a)) for a, b in spans)
    F[:, FI["hours_span"]] = mask.sum(1) / 24 - 0.6
    F[:, FI["late_open"]] = np.array([1.0 if (c >= 22 or c <= o) else 0.0 for o, c in hours]) - 0.5
    F[:, FI["early_open"]] = np.array([1.0 if o <= 6 else 0.0 for o, _ in hours]) - 0.5
    F[:, FI["weekend_open"]] = np.array([1.0 if w else 0.0 for w in weekend]) - 0.5
    return F, {"hours_mask": mask, "weekend": np.array(weekend), "hours": hours, "hours_source": hours_src, "prices": prices, "quality": qual,
               "attr_sources": sources}


# ---------------------------------------------------------------- generation
@dataclass
class Genome:
    G: np.ndarray            # N x 615 parameter values (float32)
    Z: np.ndarray            # N x len(COLS) latent + covariates
    mode: np.ndarray
    dist: np.ndarray         # N x J road-distance estimate
    reach: np.ndarray        # N x J bool
    lin_scale: float
    channels: dict


def generate(rng: np.random.Generator, *, age: np.ndarray, female: np.ndarray, seg_keys: list[str], seg: np.ndarray, zone_pop: np.ndarray,
             zone_act: np.ndarray, lat: np.ndarray, lng: np.ndarray, zi: np.ndarray, blat: np.ndarray, blng: np.ndarray, circuity: float,
             max_km: float, seg_dt: np.ndarray, hh_size: float = 4.2, income_z: np.ndarray | None = None,
             dist_km: np.ndarray | None = None, walk_min: np.ndarray | None = None) -> Genome:
    from ..geo import haversine_km

    N = age.size
    # ---- conditional latent draw: observed = (age_obs, income_obs)
    age_z = (age - 34.0) / 15.0
    # observed income signal: the agent's real national consumption rank (z) when the income layer ran, else segment mean
    inc_obs = income_z if income_z is not None else np.array([_SEG_INCOME.get(k, 0.0) for k in seg_keys])[seg] / 1.0
    o_idx = [NL, NL + 1]
    u_idx = list(range(NL))
    S_oo = CORR[np.ix_(o_idx, o_idx)]
    S_uo = CORR[np.ix_(u_idx, o_idx)]
    S_uu = CORR[np.ix_(u_idx, u_idx)]
    A = S_uo @ np.linalg.inv(S_oo)
    cond_cov = S_uu - A @ S_uo.T
    w, v = np.linalg.eigh((cond_cov + cond_cov.T) / 2)
    Lc = v @ np.diag(np.sqrt(np.clip(w, 1e-6, None)))
    obs = np.stack([np.clip(age_z, -2.5, 3.5), inc_obs], 1)
    lat_z = obs @ A.T + rng.standard_normal((N, NL)) @ Lc.T
    dens = np.log1p(zone_pop[zi] + 1.0)
    dens_z = (dens - dens.mean()) / (dens.std() + 1e-9)
    Z = np.concatenate([lat_z, age_z[:, None], (female.astype(float) - 0.5)[:, None] * 2, dens_z[:, None], age_z[:, None]], 1)

    # ---- generated parameters
    X = _MU[None, :] + Z @ _LM + rng.standard_normal((N, len(_GEN))) * _SD[None, :]
    Gg = _transform(X)
    G = np.zeros((N, GENOME_SIZE), np.float32)
    G[:, _GEN] = Gg.astype(np.float32)
    for k, i in LAT.items():
        G[:, KI[f"lt_{k}"]] = lat_z[:, i]

    # ---- travel mode from access x preference (multinomial logit)
    acc = np.stack([G[:, KI[f"mb_access_{m[0]}"]] for m in MODES], 1)
    prf = np.stack([G[:, KI[f"mb_pref_{m[0]}"]] for m in MODES], 1)
    base = np.log(MODE_BASE_SHARES)
    util = base + 3.0 * (acc - 0.5) + 2.0 * (prf - 0.5) + rng.gumbel(0, 1, (N, len(MODES)))
    mode = np.argmax(util, 1)
    speed = np.array([m[1] for m in MODES])[mode]
    mtol = np.array([m[2] for m in MODES])[mode]

    # ---- real geometry: distances to every business
    if dist_km is not None:  # road-network distance (OSRM) supplied by the caller
        dist = np.maximum(dist_km, 0.05)
    else:
        dist = np.maximum(haversine_km(lat[:, None], lng[:, None], blat[None, :], blng[None, :]) * circuity, 0.1)
    tol = seg_dt * mtol * G[:, KI["mb_dist_tol"]]
    reach = dist <= (max_km * tol)[:, None]
    tmin = dist / speed[:, None] * 60 + np.where(mode == 0, 0, 4)[:, None]  # + access / parking minutes for vehicles
    if walk_min is not None:  # walkers: routed walking time
        tmin = np.where((mode == 0)[:, None], walk_min, tmin)

    ev = {
        "ev_lat": lat, "ev_lng": lng, "ev_zone": zi, "ev_zone_population": zone_pop[zi], "ev_zone_activity": zone_act[zi], "ev_zone_density_z": dens_z,
        "ev_age": age, "ev_female": female.astype(float), "ev_household_size": np.clip(hh_size + Z[:, CI["family_load"]] * 0.9 + rng.normal(0, .5, N), 1, 10).round(),
        "ev_segment": seg, "ev_mode": mode, "ev_mode_speed": speed, "ev_dist_site": dist[:, 0], "ev_time_site": tmin[:, 0],
        "ev_reach_site": reach[:, 0].astype(float), "ev_in_market": np.zeros(N),
    }
    for k, v_ in ev.items():
        G[:, KI[k]] = v_
    # competitive geography
    for r in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        G[:, KI[f"cg_ring_{str(r).replace('.', '_')}km"]] = (dist[:, 1:] <= r).sum(1) if dist.shape[1] > 1 else 0
    order = np.argsort(dist, 1)
    ds = np.take_along_axis(dist, order, 1)
    ts = np.take_along_axis(tmin, order, 1)
    for n in range(10):
        G[:, KI[f"cg_d{n + 1:02d}"]] = ds[:, n] if n < ds.shape[1] else np.nan
        G[:, KI[f"cg_t{n + 1:02d}"]] = ts[:, n] if n < ts.shape[1] else np.nan
    G[:, KI["cg_n_reach"]] = reach.sum(1)
    G[:, KI["cg_rank_site"]] = (dist < dist[:, :1]).sum(1) + 1
    G[:, KI["cg_gap_site"]] = dist[:, 0] - (dist[:, 1:].min(1) if dist.shape[1] > 1 else dist[:, 0])
    nr = np.maximum(reach.sum(1), 1)
    G[:, KI["cg_mean_t"]] = np.where(reach, tmin, 0).sum(1) / nr
    return Genome(G=G, Z=Z, mode=mode, dist=dist, reach=reach, lin_scale=1.0, channels={"tmin": tmin})


# ---------------------------------------------------------------- utility assembly
UTIL_IDX = np.array([i for i, p in enumerate(REG) if p.mechanism == "utility" and p.feat and p.block != "importance"])
IMP_IDX = np.array([KI[f"im_{k}"] for k, _ in ATTRS])
EXP_IDX = np.array([KI[f"ex_{k}"] for k, _ in ATTRS])
CHANNEL_GROUPS = ["price", "quality", "travel", "time_fit", "attributes", "expectation", "trust_novelty", "lifestyle_fit"]
_TRUST_FEATS = {"is_new", "established", "has_reviews"}


def _zcols(G: np.ndarray, idx: np.ndarray) -> np.ndarray:
    X = G[:, idx].astype(np.float64)
    mu = np.nanmean(X, 0)
    sd = np.nanstd(X, 0) + 1e-9
    return np.nan_to_num((X - mu) / sd)


def mech_index(G: np.ndarray, mech: str, target_sd: float) -> np.ndarray:
    """Weighted sum of z-scored parameters belonging to a mechanism, scaled to ``target_sd``."""
    idx = np.array([i for i, p in enumerate(REG) if p.mechanism == mech and p.origin == "generated" and p.w != 0])
    if idx.size == 0:
        return np.zeros(G.shape[0])
    w = np.array([REG[i].w for i in idx])
    s = _zcols(G, idx) @ w
    sd = s.std()
    return s / sd * target_sd if sd > 0 else s


def relevance(arch_key: str) -> np.ndarray:
    core = set(_REL[arch_key].split())
    return np.array([1.0 if k in core else 0.25 for k, _ in ATTRS])


@dataclass
class UtilityParts:
    parts: dict          # channel -> N x J
    total: np.ndarray    # N x J (with -inf for out of reach)
    outside: np.ndarray  # N
    noise: np.ndarray    # N
    lin_contrib_w: np.ndarray  # P_util x J effective weights (for per-param attribution)
    lin_scale: float


def assemble_utility(arch_key: str, gen: Genome, F: np.ndarray, meta: dict, P: dict, ref_price: float, seg_psens: np.ndarray,
                     *, lin_target_sd: float = 0.45, beta_time: float = 1.2, beta_attr: float = 2.2, beta_exp: float = 2.0) -> UtilityParts:
    G = gen.G
    N, J = G.shape[0], F.shape[0]
    prices = meta["prices"]
    g = lambda k: G[:, KI[k]].astype(float)  # noqa: E731
    c = lambda k: g(k) - 0.5  # noqa: E731  centred 0-1 parameter
    # ---- price: WTP, its flexibility and caps; sensitivity with anchoring; loss aversion above WTP
    wtp = ref_price * g("ec_wtp_multiple") * (1 + 0.25 * c("ec_budget_flex")) * (1 + 0.15 * g("ec_corporate_benefit"))
    wtp_cap = ref_price * g("ec_spend_monthly_cat")  # hard ceiling of monthly category spend
    psens = (seg_psens * g("ec_price_sens") * (1 + 0.2 * c("ec_ref_anchor") + 0.2 * c("bh_anchoring") + 0.15 * c("ec_ref_drift")
             + 0.3 * c("ec_affordability_stress")) * (1 + 0.15 * g("ec_student_discount_elig") + 0.1 * g("ec_senior_discount_elig")))
    la = g("ec_loss_aversion") * (1 + 0.3 * c("bh_loss_framing") + 0.3 * c("bh_mental_accounting") + 0.4 * c("co_budget_cap_hard"))
    over = np.log(np.maximum(prices[None, :] / wtp[:, None], 1.0))
    shock = np.maximum(prices[None, :] / (wtp * g("ec_sticker_shock"))[:, None] - 1.0, 0)
    capped = (prices[None, :] > wtp_cap[:, None]) * (1.5 + 2.0 * g("co_budget_cap_hard"))[:, None]
    price = -P["beta_price"] * psens[:, None] * np.log(prices[None, :] / ref_price) - la[:, None] * over - 2.0 * shock - capped
    # quality
    quality = np.repeat((P["beta_quality"] * (meta["quality"] - 0.5))[None, :], N, 0)
    # ---- travel: distance decay x personal tolerance x friction (13 travel parameters), plus time cost and trip-time ceiling
    friction = np.exp(mech_index(G, "travel", 0.2))
    decay = P["distance_decay"] * friction / np.maximum(g("mb_dist_tol"), 0.2)
    tmin = gen.channels["tmin"]
    tmax = g("mb_max_trip_min")
    visits = 12.0 if arch_key == "membership" else 1.0
    time_cost = 2 * visits * tmin / 60 * g("mb_value_of_time")[:, None] / max(ref_price, 1.0)
    walk_pen = np.where(gen.mode[:, None] == 0, np.clip(gen.dist / g("mb_walk_tolerance")[:, None] - 1, 0, 3), 0)
    travel = -decay[:, None] * gen.dist - 0.8 * np.clip(tmin / tmax[:, None] - 1.0, 0, 3) - 0.35 * np.clip(time_cost, 0, 3) - 0.5 * walk_pen
    # time fit: weekday/weekend availability vs opening mask
    wd = np.stack([G[:, KI[f"tm_wd_{h:02d}"]] for h in range(24)], 1).astype(float)
    we = np.stack([G[:, KI[f"tm_we_{h:02d}"]] for h in range(24)], 1).astype(float)
    dw = np.stack([G[:, KI[f"tm_day_{d}"]] for d in ("mon", "tue", "wed", "thu", "fri", "sat", "sun")], 1).astype(float)
    wd_w = dw[:, :5].sum(1, keepdims=True)
    we_w = dw[:, 5:].sum(1, keepdims=True)
    mask = meta["hours_mask"]
    fit_wd = (wd @ mask.T) / np.maximum(wd.sum(1, keepdims=True), 1e-6)
    fit_we = (we @ mask.T) / np.maximum(we.sum(1, keepdims=True), 1e-6) * meta["weekend"][None, :]
    fit = (fit_wd * wd_w + fit_we * we_w) / np.maximum(wd_w + we_w, 1e-6)
    rigidity = np.clip(0.5 + g("co_time_window") + 0.5 * mech_index(G, "time_fit", 0.5), 0.2, 2.5)
    time_fit = beta_time * rigidity[:, None] * (fit - 0.75)
    # attributes: importance x relevance x attribute level
    rel = relevance(arch_key)
    imp = G[:, IMP_IDX].astype(float) * rel[None, :]
    attr = F[:, len(FEATURES) - len(ATTRS):]
    attributes = beta_attr * (imp @ attr.T) / rel.sum()
    # expectation gaps: penalty if attribute level below the agent's minimum, weighted by importance
    thr = G[:, EXP_IDX].astype(float) - 0.5
    gap = np.maximum(thr[:, None, :] - attr[None, :, :], 0)  # N x J x A
    expectation = -beta_exp * (gap * imp[:, None, :]).sum(2) / rel.sum()
    # linear modulators: z(param) * w * feature
    Zu = _zcols(G, UTIL_IDX)
    Wf = np.array([[REG[i].w * F[j, FI[REG[i].feat]] for j in range(J)] for i in UTIL_IDX])  # P_u x J
    is_trust = np.array([REG[i].feat in _TRUST_FEATS for i in UTIL_IDX])
    raw_trust = Zu[:, is_trust] @ Wf[is_trust]
    raw_life = Zu[:, ~is_trust] @ Wf[~is_trust]
    tot = raw_trust + raw_life
    sd = float(np.std(tot - tot.mean(1, keepdims=True))) or 1.0
    scale = lin_target_sd / sd
    trust = raw_trust * scale
    life = raw_life * scale
    parts = {"price": price, "quality": quality, "travel": travel, "time_fit": time_fit, "attributes": attributes,
             "expectation": expectation, "trust_novelty": trust, "lifestyle_fit": life}
    total = sum(parts.values())
    total = np.where(gen.reach, total, -np.inf)
    outside = P["outside_utility"] + mech_index(G, "outside", 0.35)
    noise = np.clip(1.0 + mech_index(G, "noise", 0.18), 0.6, 1.6)
    return UtilityParts(parts=parts, total=total, outside=outside, noise=noise, lin_contrib_w=Wf * scale, lin_scale=scale)


def channel_awareness(arch_key: str, G: np.ndarray) -> np.ndarray:
    """Per-agent multiplier on paid-awareness hazard from 48 channel parameters x the category's media mix."""
    mix = _MIX[arch_key]
    m = np.array([mix.get(k, 0.02) for k, _ in CHANNELS])
    m = m / m.sum()
    eff = np.stack([G[:, KI[f"ch_{k}_reach"]] * G[:, KI[f"ch_{k}_trust"]] * G[:, KI[f"ch_{k}_resp"]] for k, _ in CHANNELS], 1).astype(float)
    a = eff @ m
    a = a * np.exp(mech_index(G, "awareness", 0.25))
    return a / max(a.mean(), 1e-9)


def participation_index(arch_key: str, G: np.ndarray, month0: int, horizon_days: int) -> np.ndarray:
    focal, subs, comp = (s.split() for s in _CAT_ROLE[arch_key])
    aff = lambda names: np.mean([G[:, KI[f"af_{c}"]] for c in names], 0).astype(float)  # noqa: E731
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)  # noqa: E731
    related = set(focal) | set(subs) | set(comp)
    other = [c_ for c_ in CATEGORIES if c_ not in related]
    # share-of-wallet / share-of-time: strong interests elsewhere slightly reduce participation in this category
    idx = (0.55 * z(aff(focal)) + 0.15 * z(aff(comp)) - 0.15 * z(aff(subs)) - 0.08 * z(aff(other))
           + mech_index(G, "participation", 0.35))
    months = [(month0 + int(d / 30.4)) % 12 for d in range(0, horizon_days, 30)] or [month0]
    names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    seas = np.mean([G[:, KI[f"tm_month_{names[m]}"]] for m in months], 0).astype(float)
    return idx + np.log(seas)


def outside_substitutes(arch_key: str, G: np.ndarray) -> np.ndarray:
    _, subs, _ = (s.split() for s in _CAT_ROLE[arch_key])
    x = np.mean([G[:, KI[f"af_{c}"]] for c in subs], 0).astype(float)
    return 0.3 * (x - x.mean()) / (x.std() + 1e-9)


# ---------------------------------------------------------------- explanation of one agent
def explain(i: int, gen: Genome, up: UtilityParts, names: list[str], final_choice: int, G_pct: np.ndarray | None = None) -> dict:
    G = gen.G
    J = up.total.shape[1]
    opts = []
    for j in range(J):
        reach = bool(gen.reach[i, j])
        opts.append({"idx": j, "name": names[j], "reachable": reach, "dist_km": round(float(gen.dist[i, j]), 2),
                     "time_min": round(float(gen.channels["tmin"][i, j]), 1),
                     "utility": round(float(up.total[i, j]), 3) if reach else None,
                     "parts": {k: round(float(v[i, j]), 3) for k, v in up.parts.items()}})
    reach_opts = [o for o in opts if o["reachable"]]
    reach_opts.sort(key=lambda o: -o["utility"])
    top = reach_opts[:6]
    if all(o["idx"] != 0 for o in top):
        top.append(opts[0])
    if len(top) < 3:  # out-of-range agent: show the nearest options it will not consider
        for o in sorted((o for o in opts if not o["reachable"] and o not in top), key=lambda o: o["dist_km"])[:3 - len(top)]:
            top.append(o)
    # driver attribution: chosen (or best) vs your business
    ref = final_choice if final_choice >= 0 else (reach_opts[0]["idx"] if reach_opts else 0)
    Zu = _zcols(G, UTIL_IDX)[i]
    diff_w = up.lin_contrib_w[:, ref] - up.lin_contrib_w[:, 0]
    contrib = Zu * diff_w
    drivers = []
    for k in np.argsort(-np.abs(contrib))[:8]:
        p = REG[UTIL_IDX[k]]
        drivers.append({"key": p.key, "label": p.label, "feat": p.feat, "value": float(G[i, UTIL_IDX[k]]), "z": round(float(Zu[k]), 2),
                        "effect": round(float(contrib[k]), 3)})
    vals = G[i].astype(float)
    pct = G_pct[i].tolist() if G_pct is not None else None
    return {
        "agent": i, "final_choice": final_choice, "outside_utility": round(float(up.outside[i]), 3), "noise_scale": round(float(up.noise[i]), 3),
        "options": top, "drivers_vs_you": drivers, "ref_option": ref,
        "genome": [None if not np.isfinite(v) else round(v, 4) for v in vals], "percentile": pct,
    }


def percentiles(G: np.ndarray) -> np.ndarray:
    """Per-parameter population percentile (0-100, uint8) for every agent — used by the X-ray and DNA matrix."""
    N, P_ = G.shape
    out = np.empty((N, P_), np.uint8)
    pos = np.arange(N, dtype=np.int32)
    for c0 in range(0, P_, 64):  # column chunks keep peak memory low on small servers
        X = np.nan_to_num(G[:, c0:c0 + 64], nan=-1e9)
        order = np.argsort(X, 0, kind="stable").astype(np.int32)
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, pos[:, None], axis=0)
        out[:, c0:c0 + 64] = np.clip(np.round(ranks / max(1, N - 1) * 100), 0, 100).astype(np.uint8)
    return out


EXPLICIT = {
    "ec_wtp_multiple", "ec_budget_flex", "ec_corporate_benefit", "ec_spend_monthly_cat", "ec_price_sens", "ec_ref_anchor", "bh_anchoring",
    "ec_ref_drift", "ec_affordability_stress", "ec_student_discount_elig", "ec_senior_discount_elig", "ec_loss_aversion", "bh_loss_framing",
    "bh_mental_accounting", "co_budget_cap_hard", "ec_sticker_shock", "mb_dist_tol", "mb_max_trip_min", "mb_value_of_time", "mb_walk_tolerance",
    "co_time_window", "rt_satisfaction_sens", "rt_habit_rate", "rt_habit_cap", "rt_churn_base", "so_wom_propensity", "so_wom_susceptibility",
}
_MECH_INDEXED = {"participation", "outside", "noise", "awareness", "social", "retention", "travel", "time_fit"}


def audit() -> dict:
    """How each of the 615 parameters reaches a decision. Raises if any generated parameter is unused."""
    use: dict[str, list[str]] = {}
    for p in REG:
        if p.origin == "evidence":
            how = "measured from real geometry / population (placement, distances, travel)"
        elif p.origin == "latent":
            how = "latent trait driving generated parameters"
        elif p.key in EXPLICIT or p.block in ("temporal", "importance", "expectation", "channels", "affinity") or p.key.startswith("mb_access_") or p.key.startswith("mb_pref_"):
            how = f"explicit term in {p.mechanism}"
        elif p.w != 0 and p.mechanism == "utility" and p.feat:
            how = f"utility term x business feature '{p.feat}'"
        elif p.w != 0 and p.mechanism in _MECH_INDEXED:
            how = f"weighted into {p.mechanism} index"
        else:
            raise AssertionError(f"parameter {p.key} is not consumed by the model")
        use.setdefault(how.split(" x ")[0].split(" '")[0], []).append(p.key)
    return {k: len(v) for k, v in use.items()}


def month_now() -> int:
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).month - 1
