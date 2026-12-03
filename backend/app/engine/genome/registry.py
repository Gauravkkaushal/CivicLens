"""The 615-parameter registry: every parameter, its block, mechanism and distribution.

Part of the agent genome; see ``app/engine/genome/__init__.py`` and docs/GENOME.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .space import ATTRS, CATEGORIES, CHANNELS, FEATURES, GENOME_SIZE, LATENTS, MODES

# ---------------------------------------------------------------- parameter registry
@dataclass(frozen=True)
class Param:
    key: str
    label: str
    block: str
    unit: str
    origin: str          # evidence | latent | generated
    mechanism: str
    mu: float = 0.0
    loads: tuple = ()     # ((column, coef), ...)
    sd: float = 0.6
    tr: str = "sig"       # sig | logn | lin | raw
    lo: float = 0.0
    hi: float = 1.0
    w: float = 0.0        # signed weight within its mechanism
    feat: str | None = None  # business feature it interacts with (utility mechanism)

    def public(self) -> dict:
        return {"key": self.key, "label": self.label, "block": self.block, "unit": self.unit, "origin": self.origin,
                "mechanism": self.mechanism, "w": self.w, "feat": self.feat,
                "loads": {a: b for a, b in self.loads}, "sd": self.sd, "transform": self.tr, "range": [self.lo, self.hi]}


def _L(s: str) -> tuple:
    out = []
    for tok in s.split():
        k, v = tok.split(":")
        out.append((k, float(v)))
    return tuple(out)


REG: list[Param] = []


def P(key, label, block, unit, mech, loads="", mu=0.0, sd=0.6, tr="sig", lo=0.0, hi=1.0, w=0.0, feat=None, origin="generated"):
    REG.append(Param(key, label, block, unit, origin, mech, mu, _L(loads), sd, tr, lo, hi, w, feat))


BLOCKS = {
    "evidence": "Placement & real geography", "latent": "Latent traits", "economics": "Economics & price psychology",
    "temporal": "Time availability", "importance": "Attribute importance", "expectation": "Expectation thresholds",
    "channels": "Media & channel receptivity", "social": "Social influence", "mobility": "Mobility & travel",
    "competition": "Competitive geography", "behavior": "Decision psychology", "retention": "Retention & loyalty",
    "affinity": "Category affinities", "lifestyle": "Lifestyle & needs", "digital": "Digital behaviour", "constraints": "Constraints & context",
}

# 1. evidence (16) — values computed, not generated
for k, lbl, unit, mech in [
    ("lat", "Latitude", "°", "placement"), ("lng", "Longitude", "°", "placement"), ("zone", "Demand zone index", "id", "placement"),
    ("zone_population", "Residents in agent's zone (WorldPop)", "people", "placement"), ("zone_activity", "Activity points in zone (OSM)", "count", "participation"),
    ("zone_density_z", "Zone density z-score", "z", "social"), ("age", "Age (WorldPop age–sex structure)", "years", "participation"),
    ("female", "Female", "flag", "participation"), ("household_size", "Household size", "people", "participation"),
    ("segment", "Income segment", "id", "price"), ("mode", "Main travel mode", "id", "travel"), ("mode_speed", "Travel speed of main mode", "km/h", "travel"),
    ("dist_site", "Road distance to your site", "km", "travel"), ("time_site", "Travel time to your site", "min", "travel"),
    ("reach_site", "Your site inside consideration range", "flag", "travel"), ("in_market", "In market this horizon", "flag", "participation"),
]:
    REG.append(Param(f"ev_{k}", lbl, "evidence", unit, "evidence", mech, tr="raw"))

# 2. latent (16)
for k, lbl in LATENTS:
    mech = {"income": "price", "price_consc": "price", "quality_orient": "utility", "convenience": "travel", "novelty": "utility", "social": "social",
            "digital": "awareness", "health": "participation", "status": "utility", "time_poverty": "time_fit", "habit": "retention",
            "risk_aversion": "utility", "family_load": "participation", "mobility": "travel", "locality": "travel", "planning": "retention"}[k]
    REG.append(Param(f"lt_{k}", lbl, "latent", "z", "latent", mech, tr="raw"))

# 3. economics (52)
E = "economics"
P("ec_wtp_multiple", "Willingness to pay (× local reference price)", E, "×", "price", "income:.35 status:.15 price_consc:-.2 quality_orient:.1", sd=.38, tr="logn", lo=1.0, hi=6.0)
P("ec_price_sens", "Price sensitivity multiplier", E, "×", "price", "price_consc:.35 income:-.2 planning:.08", sd=.2, tr="logn", lo=1.0, hi=4.0)
P("ec_loss_aversion", "Loss aversion above WTP", E, "×", "price", "risk_aversion:.3 price_consc:.2", sd=.25, tr="logn", lo=2.5, hi=8.0)
P("ec_sticker_shock", "Sticker-shock threshold (× WTP)", E, "×", "price", "income:.15 price_consc:-.15", mu=0.0, sd=.12, tr="logn", lo=1.05, hi=2.0)
P("ec_budget_share", "Share of discretionary budget for category", E, "share", "participation", "income:.3 health:.2 status:.2 price_consc:-.25", mu=-2.6, sd=.5, w=.18)
P("ec_budget_flex", "Budget flexibility", E, "0-1", "price", "income:.4 planning:-.2", w=.0)
P("ec_discount_resp", "Responsiveness to discounts", E, "0-1", "utility", "price_consc:.5 novelty:.15", w=-.25, feat="price_rel")
P("ec_bundle_aff", "Bundle / package affinity", E, "0-1", "utility", "planning:.3 price_consc:.25", w=.08, feat="attr_extras")
P("ec_upfront_tol", "Tolerance for upfront payment", E, "0-1", "retention", "income:.4 planning:.3 risk_aversion:-.2", w=.12)
P("ec_installment", "Preference for instalments", E, "0-1", "utility", "income:-.35 planning:.15", w=.05, feat="attr_digital_pay")
P("ec_cash_pref", "Cash preference", E, "0-1", "utility", "digital:-.6 age:.3", w=-.12, feat="attr_digital_pay")
P("ec_upi_pref", "UPI preference", E, "0-1", "utility", "digital:.6 age:-.2", w=.15, feat="attr_digital_pay")
P("ec_card_pref", "Card preference", E, "0-1", "utility", "income:.4 digital:.3", w=.06, feat="attr_digital_pay")
P("ec_fairness", "Price-fairness sensitivity", E, "0-1", "utility", "price_consc:.4 social:.1", w=-.2, feat="price_rel")
P("ec_premium_will", "Willingness to pay for premium tier", E, "0-1", "utility", "status:.45 income:.35 quality_orient:.2", w=.35, feat="premium")
P("ec_budget_tier_pull", "Attraction to budget tier", E, "0-1", "utility", "price_consc:.5 income:-.4", w=.3, feat="budget")
P("ec_switch_cost", "Perceived switching cost", E, "0-1", "retention", "habit:.4 risk_aversion:.3", w=-.3)
P("ec_ref_anchor", "Reference-price anchoring", E, "0-1", "price", "planning:.3 price_consc:.3", w=0)
P("ec_ref_drift", "Reference-price drift from last paid", E, "0-1", "price", "habit:.3", w=0)
P("ec_income_stability", "Income stability", E, "0-1", "retention", "income:.4 planning:.2 age:.1", w=-.2)
P("ec_debt_aversion", "Debt aversion", E, "0-1", "utility", "risk_aversion:.4 age:.2", w=-.05, feat="premium")
P("ec_value_focus", "Value-for-money focus", E, "0-1", "utility", "price_consc:.4 quality_orient:.2", w=.15, feat="attr_portion")
P("ec_tip_prop", "Tipping / extras spend propensity", E, "0-1", "utility", "income:.3 social:.2", w=.04, feat="attr_extras")
P("ec_impulse_spend", "Impulse spending", E, "0-1", "participation", "novelty:.35 planning:-.4 income:.15", w=.08)
P("ec_saving_mode", "Currently in saving mode", E, "0-1", "participation", "price_consc:.3 family_load:.25 income:-.3", w=-.12)
P("ec_promo_wait", "Waits for promotions before buying", E, "0-1", "retention", "price_consc:.4 planning:.3", w=-.05)
P("ec_free_trial_resp", "Response to free trials", E, "0-1", "utility", "price_consc:.3 novelty:.3 risk_aversion:.2", w=.18, feat="attr_trial")
P("ec_membership_pref", "Prefers subscription over pay-per-use", E, "0-1", "retention", "planning:.35 habit:.3 income:.15", w=.15)
P("ec_price_memory", "Price recall accuracy", E, "0-1", "utility", "planning:.4 price_consc:.3", w=-.08, feat="price_rel")
P("ec_compare_prices", "Compares prices across options", E, "0-1", "utility", "price_consc:.45 digital:.2", w=-.18, feat="price_rel")
P("ec_quality_price_inference", "Infers quality from price", E, "0-1", "utility", "status:.3 risk_aversion:.2 price_consc:-.3", w=.12, feat="premium")
P("ec_household_budget_pressure", "Household budget pressure", E, "0-1", "participation", "family_load:.4 income:-.4", w=-.15)
P("ec_disc_income", "Discretionary income index", E, "index", "participation", "income:.6 family_load:-.2", w=.18)
P("ec_spend_monthly_cat", "Monthly spend capacity for category (× ref)", E, "×", "price", "income:.4 status:.15 price_consc:-.2", sd=.35, tr="logn", lo=1.2, hi=8.0)
P("ec_gst_awareness", "Sensitivity to taxes & hidden fees", E, "0-1", "utility", "planning:.3 price_consc:.3", w=-.06, feat="price_rel")
P("ec_cashback_pull", "Cashback / wallet offer pull", E, "0-1", "utility", "digital:.4 price_consc:.3", w=.06, feat="attr_digital_pay")
P("ec_corporate_benefit", "Has employer / corporate benefit", E, "0-1", "price", "income:.4 time_poverty:.2", mu=-1.2, w=0)
P("ec_student_discount_elig", "Eligible for student pricing", E, "0-1", "price", "age:-.9 income:-.2", mu=-1.0, w=0)
P("ec_senior_discount_elig", "Eligible for senior pricing", E, "0-1", "price", "age:1.1", mu=-1.6, w=0)
P("ec_risk_of_overpay", "Fear of overpaying", E, "0-1", "utility", "risk_aversion:.35 price_consc:.3", w=-.1, feat="premium")
P("ec_luxury_signal", "Values luxury signalling", E, "0-1", "utility", "status:.6 income:.3", w=.18, feat="attr_brand")
P("ec_negotiation", "Negotiation propensity", E, "0-1", "utility", "price_consc:.4 social:.1 digital:-.15", w=-.05, feat="established")
P("ec_paid_ads_trust", "Trust in paid promotions", E, "0-1", "awareness", "novelty:.2 age:-.15 planning:-.1", w=.1)
P("ec_sunk_cost", "Sunk-cost effect (stays after paying)", E, "0-1", "retention", "risk_aversion:.3 habit:.2", w=-.15)
P("ec_family_pricing_pull", "Pull of family / couple pricing", E, "0-1", "utility", "family_load:.5", w=.06, feat="attr_family")
P("ec_monthly_cycle", "Salary-cycle spending effect", E, "0-1", "participation", "income:-.2 planning:-.15", w=.04)
P("ec_price_threshold_round", "Sensitivity to price endings (₹999 vs ₹1,000)", E, "0-1", "utility", "price_consc:.3 planning:-.2", w=-.03, feat="price_rel")
P("ec_willing_deposit", "Willing to pay deposits / joining fees", E, "0-1", "retention", "income:.4 planning:.2", w=.06)
P("ec_premium_service_add", "Buys add-on services", E, "0-1", "utility", "income:.35 status:.25 novelty:.15", w=.08, feat="attr_extras")
P("ec_coupon_use", "Coupon usage", E, "0-1", "awareness", "price_consc:.45 digital:.25", w=.08)
P("ec_affordability_stress", "Affordability stress at your price", E, "0-1", "price", "income:-.5 family_load:.2", w=0)
P("ec_value_seek_new", "Tries new places for better value", E, "0-1", "utility", "price_consc:.3 novelty:.3 habit:-.3", w=.1, feat="is_new")

# 4. temporal (24 weekday hours + 24 weekend hours + 7 days + 12 months = 67)
_WD = [-3.2, -3.4, -3.5, -3.5, -2.8, -0.9, 0.6, 1.2, 0.6, -0.2, -0.5, -0.4, -0.2, -0.4, -0.6, -0.5, -0.1, 0.6, 1.3, 1.4, 1.0, 0.3, -0.8, -2.2]
_WE = [-3.0, -3.3, -3.5, -3.5, -3.0, -1.6, -0.4, 0.5, 1.0, 1.1, 1.0, 0.8, 0.5, 0.2, 0.2, 0.4, 0.7, 1.0, 1.2, 1.2, 1.0, 0.5, -0.4, -1.6]
for h in range(24):
    tp = -0.5 if 9 <= h <= 17 else (0.3 if h in (6, 7, 20, 21) else 0.0)
    P(f"tm_wd_{h:02d}", f"Weekday availability {h:02d}:00–{h + 1:02d}:00", "temporal", "0-1", "time_fit",
      f"time_poverty:{tp} age:{0.25 if 9 <= h <= 16 else -0.1} family_load:{-0.3 if h in (7, 8, 18, 19) else 0.0}", mu=_WD[h], sd=.7)
for h in range(24):
    P(f"tm_we_{h:02d}", f"Weekend availability {h:02d}:00–{h + 1:02d}:00", "temporal", "0-1", "time_fit",
      f"family_load:{-0.25 if 10 <= h <= 13 else 0.0} social:{0.3 if h >= 19 else 0.0}", mu=_WE[h], sd=.7)
for d, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]):
    P(f"tm_day_{name.lower()}", f"Likelihood of visiting on {name}", "temporal", "0-1", "time_fit",
      f"time_poverty:{-0.25 if d < 5 else 0.2} social:{0.2 if d >= 4 else 0.0}", mu=0.6 if d < 5 else 0.9, sd=.5)
for mth, name in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]):
    base = [0.35, 0.15, 0.0, -0.05, -0.2, -0.25, -0.3, -0.2, -0.05, 0.15, 0.2, 0.1][mth]
    P(f"tm_month_{name.lower()}", f"Seasonal propensity in {name}", "temporal", "×", "participation", f"health:{0.15 if mth == 0 else 0.0}",
      mu=base, sd=.25, tr="logn", lo=1.0, hi=3.0)

# 5. importance (40) & 6. expectation thresholds (40)
for k, lbl in ATTRS:
    loads = {
        "cleanliness": "quality_orient:.3 age:.15", "staff": "social:.3 quality_orient:.2", "wait": "time_poverty:.5 convenience:.3",
        "parking": "mobility:.5 income:.3", "ac": "income:.3 quality_orient:.2", "ambience": "status:.4 social:.2", "hygiene": "quality_orient:.3 risk_aversion:.2 age:.15",
        "brand": "status:.5 risk_aversion:.2", "variety": "novelty:.4", "speed": "time_poverty:.5 convenience:.4", "safety": "risk_aversion:.4 female:.6",
        "women_friendly": "female:1.2", "step_free": "age:.6 family_load:.2", "wifi": "digital:.5 age:-.2", "digital_pay": "digital:.6",
        "loyalty": "habit:.4 price_consc:.3", "trial": "price_consc:.3 risk_aversion:.3 novelty:.2", "personal": "status:.3 quality_orient:.3",
        "expertise": "quality_orient:.4 health:.3", "core_quality": "quality_orient:.6", "crowding": "time_poverty:.2 quality_orient:.2 female:.2",
        "music": "age:-.4 social:.2", "light": "health:.2 quality_orient:.2", "family": "family_load:.8", "pet": "family_load:.1 locality:.2",
        "veg": "health:.3", "healthy": "health:.6", "portion": "price_consc:.4", "consistency": "habit:.4 risk_aversion:.2", "booking": "digital:.4 planning:.3",
        "delivery": "convenience:.5 time_poverty:.3", "online": "digital:.5", "community": "social:.5 locality:.3", "privacy": "female:.4 status:.2",
        "quiet": "age:.3 status:.2", "comfort": "age:.3 income:.2", "amenities": "income:.3 time_poverty:.2", "guidance": "health:.3 risk_aversion:.2 novelty:.1",
        "punctual": "planning:.4 time_poverty:.3", "extras": "income:.3 novelty:.2",
    }[k]
    P(f"im_{k}", f"Importance: {lbl}", "importance", "0-1", "utility", loads, mu=-0.2, sd=.7, w=1.0, feat=f"attr_{k}")
for k, lbl in ATTRS:
    P(f"ex_{k}", f"Minimum acceptable: {lbl}", "expectation", "0-1", "expectation", "quality_orient:.4 status:.2 price_consc:-.15", mu=-0.7, sd=.6, w=1.0, feat=f"attr_{k}")

# 7. channels (16 x 3 = 48)
_CH_LOAD = {
    "search": "digital:.5 planning:.3", "instagram": "digital:.6 age:-.5 social:.2", "whatsapp": "social:.5 locality:.2", "youtube": "digital:.4 age:-.3",
    "facebook": "age:.2 digital:.2", "aggregator": "digital:.5 convenience:.4", "reviews": "digital:.4 risk_aversion:.3", "signage": "locality:.4 mobility:-.2",
    "flyers": "age:.3 locality:.3", "newspaper": "age:.6 digital:-.3", "radio": "mobility:.4 age:.2", "outdoor": "mobility:.4",
    "events": "social:.5 novelty:.3", "referral": "social:.5", "wom": "social:.6 locality:.3", "influencer": "age:-.5 status:.3 digital:.3",
}
for k, lbl in CHANNELS:
    P(f"ch_{k}_reach", f"{lbl}: exposure", "channels", "0-1", "awareness", _CH_LOAD[k], mu=-0.3, sd=.7, w=1.0)
    P(f"ch_{k}_trust", f"{lbl}: trust", "channels", "0-1", "awareness", "risk_aversion:-.2 " + ("social:.3" if k in ("wom", "referral", "whatsapp") else "age:.1"), mu=0.0, sd=.6, w=1.0)
    P(f"ch_{k}_resp", f"{lbl}: response propensity", "channels", "0-1", "awareness", "novelty:.3 planning:-.1", mu=-0.4, sd=.6, w=1.0)

# 8. social (28)
S = "social"
for k, lbl, loads, mech, w, feat in [
    ("network_size", "Personal network size", "social:.6 age:-.1", "social", .25, None),
    ("local_ties", "Local ties in neighbourhood", "locality:.6 social:.3", "social", .25, None),
    ("wom_propensity", "Talks about places they like", "social:.5 novelty:.2", "social", .3, None),
    ("wom_susceptibility", "Influenced by friends' choices", "social:.4 risk_aversion:.2", "social", .35, None),
    ("review_reliance", "Relies on online reviews", "digital:.4 risk_aversion:.4", "utility", -.3, "is_new"),
    ("review_writer", "Writes reviews", "digital:.4 social:.3", "social", .1, None),
    ("referral_prop", "Refers others when offered reward", "social:.4 price_consc:.3", "social", .2, None),
    ("group_buying", "Buys / visits in groups", "social:.5 age:-.3", "utility", .08, "attr_community"),
    ("peer_conformity", "Conforms to peers' choices", "social:.4 risk_aversion:.3 novelty:-.2", "utility", .2, "established"),
    ("opinion_leader", "Opinion leadership", "social:.5 status:.3 novelty:.3", "social", .2, None),
    ("family_influence", "Decisions shaped by family", "family_load:.5 age:-.2", "utility", .05, "attr_family"),
    ("partner_coord", "Coordinates visits with partner", "family_load:.3 social:.2", "time_fit", .1, None),
    ("community_belonging", "Wants a community", "social:.4 locality:.3", "utility", .15, "attr_community"),
    ("status_display", "Shares visits on social media", "status:.4 digital:.4 age:-.3", "utility", .1, "attr_ambience"),
    ("neg_wom", "Shares bad experiences", "social:.3 quality_orient:.3", "retention", .2, None),
    ("herding", "Follows crowded places", "social:.3 risk_aversion:.2", "utility", .12, "established"),
    ("contrarian", "Avoids popular places", "novelty:.3 status:.2 social:-.2", "utility", .1, "is_new"),
    ("trust_strangers", "Trust in strangers' opinions", "digital:.3 age:-.2", "social", .1, None),
    ("rwa_member", "Resident-association / society member", "locality:.5 age:.3", "social", .1, None),
    ("workplace_network", "Hears about places at work", "time_poverty:.3 social:.3", "social", .1, None),
    ("student_network", "Campus / batch network", "age:-.9", "social", .12, None),
    ("whatsapp_groups", "Active local WhatsApp groups", "social:.4 locality:.3 age:.1", "social", .15, None),
    ("influencer_follow", "Follows local influencers", "digital:.5 age:-.4", "awareness", .1, None),
    ("celebrity_endorse", "Swayed by endorsements", "status:.4 age:-.2", "utility", .05, "attr_brand"),
    ("recommendation_seek", "Asks for recommendations", "risk_aversion:.3 social:.3", "social", .15, None),
    ("loyal_advocate", "Becomes a vocal advocate", "habit:.3 social:.4", "social", .2, None),
    ("social_proof_need", "Needs social proof before trying", "risk_aversion:.5 novelty:-.3", "utility", -.25, "is_new"),
    ("gossip_reach", "Reach of local gossip", "locality:.4 social:.3", "social", .1, None),
]:
    P(f"so_{k}", lbl, S, "0-1", mech, loads, w=w, feat=feat)

# 9. mobility (28)
M = "mobility"
for k, sp, _tol in MODES:
    ld = {"walk": "mobility:-.4 age:.2 income:-.3", "two_wheeler": "mobility:.4 age:-.3 female:-.3", "car": "income:.8 mobility:.4 age:.2",
          "auto": "mobility:-.1 income:.1", "bus": "income:-.5 mobility:-.2", "metro": "density:.4 time_poverty:.3", "cycle": "age:-.4 health:.4 income:-.2"}[k]
    P(f"mb_access_{k}", f"Access to {k.replace('_', '-')}", M, "0-1", "travel", ld, mu=-0.2, sd=.8)
for k, sp, _tol in MODES:
    P(f"mb_pref_{k}", f"Preference for {k.replace('_', '-')}", M, "0-1", "travel", {"walk": "health:.3 locality:.3", "two_wheeler": "time_poverty:.3",
      "car": "status:.4 income:.3", "auto": "convenience:.3", "bus": "price_consc:.4", "metro": "time_poverty:.3 planning:.2", "cycle": "health:.5"}[k], sd=.7)
for k, lbl, loads, unit, tr, lo, hi, mu, sd, w in [
    ("dist_tol", "Distance tolerance multiplier", "mobility:.3 convenience:-.25 time_poverty:-.2 locality:-.15 age:-.1", "×", "logn", 1.0, 3.0, 0.0, .22, 0),
    ("value_of_time", "Value of time (₹/hour)", "income:.6 time_poverty:.4", "₹/h", "logn", 80.0, 2000.0, 0.0, .5, 0),
    ("max_trip_min", "Maximum acceptable trip time", "mobility:.3 time_poverty:-.3 health:.1", "min", "logn", 18.0, 60.0, 0.0, .3, 0),
    ("parking_need", "Needs parking", "income:.4 mobility:.4", "0-1", "sig", 0, 1, 0.0, .6, .25),
    ("trip_chaining", "Combines trips (on the way)", "time_poverty:.4 planning:.3", "0-1", "sig", 0, 1, 0.0, .6, -0.15),
    ("commute_pass", "Passes your site on commute", "mobility:.2 time_poverty:.2", "0-1", "sig", 0, 1, -0.8, .9, -0.2),
    ("weather_sens", "Weather sensitivity of travel", "mobility:-.3 age:.3", "0-1", "sig", 0, 1, 0.0, .6, 0.1),
    ("night_travel_comfort", "Comfort travelling at night", "female:-.8 age:-.2 mobility:.2", "0-1", "sig", 0, 1, 0.0, .6, -0.1),
    ("traffic_aversion", "Traffic aversion", "time_poverty:.4 age:.2", "0-1", "sig", 0, 1, 0.0, .6, 0.15),
    ("ride_hail_use", "Uses ride-hailing", "income:.4 digital:.3", "0-1", "sig", 0, 1, 0.0, .6, -0.05),
    ("route_familiarity", "Familiarity with local routes", "locality:.5 age:.2", "0-1", "sig", 0, 1, 0.0, .6, -0.1),
    ("home_bound", "Home-bound hours share", "family_load:.4 age:.3 time_poverty:-.2", "0-1", "sig", 0, 1, 0.0, .6, 0.1),
    ("work_dist", "Distance home → work", "mobility:.4 income:.2", "km", "logn", 6.0, 40.0, 0.0, .6, -0.05),
    ("walk_tolerance", "Walking tolerance", "health:.4 age:-.3 mobility:-.2", "km", "logn", 0.8, 4.0, 0.0, .35, -0.15),
]:
    P(f"mb_{k}", lbl, M, unit, "travel", loads, mu=mu, sd=sd, tr=tr, lo=lo, hi=hi, w=w, feat="attr_parking" if k == "parking_need" else None)

# 10. competitive geography (30) — computed from real business locations
for r in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
    REG.append(Param(f"cg_ring_{str(r).replace('.', '_')}km", f"Mapped businesses within {r} km of agent", "competition", "count", "evidence", "travel", tr="raw"))
for n in range(1, 11):
    REG.append(Param(f"cg_d{n:02d}", f"Distance to {n}{'st' if n == 1 else 'nd' if n == 2 else 'rd' if n == 3 else 'th'} nearest option", "competition", "km", "evidence", "travel", tr="raw"))
for n in range(1, 11):
    REG.append(Param(f"cg_t{n:02d}", f"Travel time to {n}{'st' if n == 1 else 'nd' if n == 2 else 'rd' if n == 3 else 'th'} nearest option", "competition", "min", "evidence", "travel", tr="raw"))
for k, lbl, unit in [("n_reach", "Options inside consideration range", "count"), ("rank_site", "Rank of your site by distance", "rank"),
                     ("gap_site", "Your distance minus nearest competitor", "km"), ("mean_t", "Mean time to options in range", "min")]:
    REG.append(Param(f"cg_{k}", lbl, "competition", unit, "evidence", "travel", tr="raw"))

# 11. behaviour (48)
B = "behavior"
for k, lbl, loads, mech, w, feat in [
    ("noise", "Choice randomness (taste noise scale)", "planning:-.3 novelty:.2", "noise", 1.0, None),
    ("inertia", "Status-quo inertia", "habit:.5 risk_aversion:.3", "retention", .35, None),
    ("variety_seek", "Variety seeking", "novelty:.6 habit:-.3", "retention", -.3, None),
    ("impulsivity", "Impulsivity", "planning:-.5 novelty:.3", "utility", .12, "is_new"),
    ("deal_seeking", "Deal seeking", "price_consc:.6", "utility", -.2, "price_rel"),
    ("trial_bias", "Willingness to try a new business", "novelty:.6 risk_aversion:-.4", "utility", .45, "is_new"),
    ("brand_trust_need", "Needs an established brand", "risk_aversion:.5 status:.2 novelty:-.3", "utility", .35, "established"),
    ("satisficing", "Satisficer (first acceptable option)", "time_poverty:.3 planning:-.3", "noise", .3, None),
    ("choice_set", "Size of considered set", "planning:.4 digital:.3", "noise", -.2, None),
    ("regret_aversion", "Regret aversion", "risk_aversion:.5", "utility", -.15, "is_new"),
    ("ambiguity_aversion", "Ambiguity aversion", "risk_aversion:.5 planning:.2", "utility", -.12, "is_new"),
    ("decision_speed", "Decision speed", "time_poverty:.3 planning:-.3 novelty:.2", "noise", .1, None),
    ("info_search", "Information search effort", "planning:.5 digital:.3", "awareness", .2, None),
    ("first_impression", "Weight on first impression", "status:.3 novelty:.2", "utility", .15, "attr_ambience"),
    ("optimism", "Optimism about new places", "novelty:.4 risk_aversion:-.3", "utility", .15, "is_new"),
    ("perfectionism", "Perfectionism", "quality_orient:.5 status:.2", "utility", .2, "quality_c"),
    ("loss_framing", "Sensitivity to loss framing", "risk_aversion:.4", "price", .0, None),
    ("default_effect", "Sticks to defaults", "habit:.4 planning:-.2", "retention", .2, None),
    ("scarcity_resp", "Responds to scarcity / urgency", "novelty:.3 planning:-.3", "awareness", .1, None),
    ("authority_resp", "Responds to expert authority", "risk_aversion:.3 health:.2", "utility", .1, "attr_expertise"),
    ("reciprocity", "Reciprocity (returns favours)", "social:.4", "retention", .1, None),
    ("commitment_consistency", "Commitment consistency", "planning:.4 habit:.3", "retention", .2, None),
    ("present_bias", "Present bias", "planning:-.5 novelty:.2", "retention", -.2, None),
    ("goal_orientation", "Goal orientation", "planning:.4 health:.3", "participation", .15, None),
    ("self_efficacy", "Self-efficacy", "health:.3 income:.2 risk_aversion:-.2", "participation", .1, None),
    ("procrastination", "Procrastination", "planning:-.5 time_poverty:.2", "participation", -.15, None),
    ("intrinsic_motiv", "Intrinsic motivation for category", "health:.5 quality_orient:.2", "participation", .2, None),
    ("extrinsic_motiv", "Extrinsic motivation (looks, status)", "status:.5 age:-.3", "participation", .1, None),
    ("anchoring", "Anchoring on first price seen", "planning:-.2 price_consc:.3", "price", .0, None),
    ("framing_sens", "Framing sensitivity", "planning:-.3", "utility", .05, "attr_trial"),
    ("decoy_sens", "Decoy-pricing sensitivity", "planning:-.2 price_consc:.2", "utility", .04, "premium"),
    ("mental_accounting", "Mental accounting strictness", "planning:.4 price_consc:.3", "price", .0, None),
    ("overconfidence", "Overconfidence in usage", "novelty:.3 planning:-.2", "participation", .1, None),
    ("attention_span", "Attention to ads", "digital:.2 age:.1 time_poverty:-.3", "awareness", .2, None),
    ("ad_fatigue", "Ad fatigue", "digital:.3 age:-.2", "awareness", -.2, None),
    ("curiosity", "Curiosity", "novelty:.6", "awareness", .2, None),
    ("brand_switch_hist", "History of switching brands", "novelty:.4 habit:-.4", "retention", -.2, None),
    ("complaint_prop", "Complaint propensity", "quality_orient:.3 status:.2", "retention", -.05, None),
    ("forgiveness", "Forgives service failures", "habit:.3 social:.2 quality_orient:-.2", "retention", .2, None),
    ("congestion_tol", "Tolerance of crowding", "social:.3 time_poverty:-.3", "utility", -.15, "attr_crowding"),
    ("queue_tol", "Tolerance of queues", "time_poverty:-.5", "utility", -.15, "attr_wait"),
    ("risk_new_place", "Perceived risk of a new place", "risk_aversion:.6", "utility", -.3, "is_new"),
    ("experiment_budget", "Budget set aside to try new things", "novelty:.4 income:.3", "utility", .15, "is_new"),
    ("routine_strength", "Routine strength", "habit:.6 planning:.2", "retention", .25, None),
    ("seasonal_motivation", "New-year / seasonal motivation", "health:.3 novelty:.3", "participation", .08, None),
    ("fomo", "Fear of missing out", "social:.4 novelty:.3 age:-.3", "awareness", .15, None),
    ("persuadability", "Persuadability", "risk_aversion:-.2 social:.3", "awareness", .15, None),
    ("rationality", "Deliberative (vs intuitive) decisions", "planning:.5", "noise", -.2, None),
]:
    P(f"bh_{k}", lbl, B, "0-1", mech, loads, w=w, feat=feat)

# 12. retention (28)
R = "retention"
for k, lbl, loads, w in [
    ("churn_base", "Baseline churn hazard", "habit:-.3 novelty:.3 planning:-.2", -.4), ("habit_rate", "Habit formation speed", "habit:.5", .5),
    ("habit_cap", "Maximum habit strength", "habit:.4 locality:.2", .3), ("habit_decay", "Habit decay when not visiting", "habit:-.4", -.2),
    ("satisfaction_sens", "Sensitivity of loyalty to satisfaction", "quality_orient:.4", .3), ("reactivation", "Reactivation propensity", "habit:.2 locality:.3", .1),
    ("loyalty_prog_resp", "Loyalty-programme response", "price_consc:.3 habit:.3", .1), ("relationship_value", "Values relationship with staff", "social:.4 age:.2", .2),
    ("commitment_months", "Preferred commitment length", "planning:.4 income:.2", .15), ("switch_threshold", "Advantage needed to switch", "habit:.4 risk_aversion:.3", .4),
    ("pause_prop", "Pauses rather than quits", "planning:.3", .1), ("moving_out_risk", "Likelihood of moving away", "age:-.4 locality:-.4", -.15),
    ("life_event_risk", "Life-event disruption risk", "family_load:.3 age:-.2", -.1), ("burnout", "Usage burnout", "time_poverty:.4 health:-.2", -.15),
    ("progress_need", "Needs visible progress", "health:.3 planning:.3", .05), ("fairness_memory", "Remembers unfair treatment", "quality_orient:.3", -.05),
    ("renewal_inertia", "Auto-renew inertia", "habit:.3 planning:-.3", .2), ("winback_resp", "Response to win-back offers", "price_consc:.4", .05),
    ("tenure_pride", "Pride in long tenure", "habit:.4 status:.2", .1), ("friend_retention", "Stays because friends attend", "social:.5", .2),
    ("crowd_churn", "Churns when crowded", "time_poverty:.3 quality_orient:.2", -.25), ("price_rise_churn", "Churns on price rises", "price_consc:.5", -.15),
    ("competitor_poach", "Susceptible to competitor offers", "price_consc:.3 novelty:.3 habit:-.3", -.2), ("visit_freq_stability", "Visit-frequency stability", "habit:.4 planning:.3", .15),
    ("seasonal_dropout", "Seasonal drop-out", "health:-.2 habit:-.3", -.1), ("payment_failure", "Payment-failure risk", "income:-.4 planning:-.3", -.05),
    ("upgrade_prop", "Upgrades plan over time", "income:.4 status:.3", .05), ("recommend_after", "Recommends after 3+ visits", "social:.4 habit:.2", .1),
]:
    P(f"rt_{k}", lbl, R, "0-1", "retention", loads, w=w)

# 13. category affinity (40)
for c in CATEGORIES:
    ld = {"gym": "health:.6 age:-.4 status:.2", "yoga": "health:.5 age:.2 female:.4", "home_fitness": "health:.3 time_poverty:.4 digital:.3",
          "sports_club": "health:.4 social:.4", "dance": "social:.4 female:.5 age:-.3", "martial_arts": "health:.3 age:-.5", "swimming": "health:.4 income:.3",
          "running_club": "health:.5 social:.3", "cafe": "social:.4 digital:.3 age:-.3", "restaurant": "income:.4 social:.3", "street_food": "price_consc:.4 age:-.3",
          "fast_food": "convenience:.4 age:-.4", "bakery": "family_load:.3", "cloud_kitchen": "digital:.4 convenience:.4", "grocery": "family_load:.5",
          "pharmacy": "age:.5", "apparel": "status:.4 female:.3", "electronics": "digital:.5 income:.3", "salon": "status:.4 female:.4", "spa": "income:.5 status:.3",
          "clinic": "age:.5 family_load:.3", "dental": "income:.2 age:.2", "coaching": "age:-.8 planning:.3", "tuition": "family_load:.6", "coworking": "digital:.5 income:.3 age:-.2",
          "hotel": "income:.5 mobility:.4", "homestay": "novelty:.4 digital:.3", "cinema": "social:.4 age:-.3", "gaming": "digital:.5 age:-.6", "bookstore": "planning:.3 quality_orient:.2",
          "pet_care": "family_load:.2 income:.2", "laundry": "time_poverty:.5", "repair": "price_consc:.3", "supplements": "health:.6 age:-.3", "health_food": "health:.6 income:.3",
          "sportswear": "health:.4 status:.3", "physio": "age:.4 health:.3", "beauty_products": "status:.4 female:.6", "online_shopping": "digital:.6 convenience:.3",
          "food_delivery": "digital:.5 convenience:.5 time_poverty:.3"}[c]
    P(f"af_{c}", f"Affinity: {c.replace('_', ' ')}", "affinity", "0-1", "participation", ld, mu=-0.4, sd=.7, w=0.0)

# 14. lifestyle & needs (50)
LS = "lifestyle"
for k, lbl, loads, mech, w, feat in [
    ("health_goal", "Active health goal", "health:.6", "participation", .25, None), ("weight_goal", "Weight-management goal", "health:.4 age:.2", "participation", .12, None),
    ("strength_goal", "Strength / muscle goal", "health:.4 age:-.4 female:-.4", "participation", .1, None), ("stress_level", "Stress level", "time_poverty:.5 family_load:.3", "participation", .05, None),
    ("sleep_regularity", "Sleep regularity", "planning:.4 time_poverty:-.3", "time_fit", .1, None), ("shift_worker", "Shift / night worker", "time_poverty:.3 income:-.2", "time_fit", .15, None),
    ("wfh", "Works from home", "digital:.4 income:.3", "time_fit", .1, None), ("student", "Student", "age:-1.4", "participation", .1, None),
    ("retired", "Retired", "age:1.4", "time_fit", .1, None), ("young_kids", "Has young children", "family_load:.8 age:-.1", "time_fit", -.15, None),
    ("elder_care", "Cares for elderly", "family_load:.5 age:.3", "time_fit", -.1, None), ("pet_owner", "Pet owner", "family_load:.2 locality:.2", "utility", .05, "attr_pet"),
    ("dietary_veg", "Vegetarian", "health:.2", "utility", .3, "attr_veg"), ("dietary_vegan", "Vegan / plant-based", "health:.3 age:-.2", "utility", .05, "attr_veg"),
    ("calorie_conscious", "Calorie conscious", "health:.5", "utility", .15, "attr_healthy"), ("eats_out_freq", "Eats out frequently", "income:.3 social:.3 age:-.2", "participation", .1, None),
    ("cooks_home", "Cooks at home", "family_load:.4 price_consc:.3", "outside", .15, None), ("late_night_life", "Late-night lifestyle", "age:-.4 social:.3", "time_fit", .1, None),
    ("early_riser", "Early riser", "age:.3 health:.3 planning:.2", "time_fit", .1, None), ("weekend_busy", "Busy weekends", "family_load:.4 social:.3", "time_fit", -.05, None),
    ("travel_freq", "Travels out of town often", "income:.4 mobility:.4", "participation", -.08, None), ("hobby_intensity", "Hobby intensity", "novelty:.3 social:.3", "participation", .05, None),
    ("screen_time", "Leisure screen time", "digital:.5 health:-.2", "outside", .08, None), ("outdoor_pref", "Prefers outdoor activities", "health:.3 social:.2", "outside", .1, None),
    ("home_activity", "Prefers home-based activities", "family_load:.3 social:-.3", "outside", .15, None), ("aesthetic_pref", "Aesthetic sensitivity", "status:.4", "utility", .1, "attr_ambience"),
    ("cleanliness_obsession", "High cleanliness standards", "quality_orient:.3 age:.2", "utility", .1, "attr_hygiene"), ("quiet_pref", "Prefers quiet places", "age:.4 social:-.2", "utility", .05, "attr_quiet"),
    ("music_pref", "Likes music / buzz", "age:-.4 social:.3", "utility", .05, "attr_music"), ("ac_need", "Needs air-conditioning", "income:.3 age:.2", "utility", .1, "attr_ac"),
    ("injury_history", "Past injury / limitation", "age:.4", "utility", .05, "attr_guidance"), ("beginner", "Beginner in category", "health:-.3 novelty:.2", "utility", .1, "attr_guidance"),
    ("expert_user", "Experienced user", "health:.4 habit:.3", "utility", .1, "attr_core_quality"), ("social_motive", "Goes for social reasons", "social:.6", "utility", .1, "attr_community"),
    ("me_time_motive", "Goes for personal time", "time_poverty:.3 social:-.2", "utility", .05, "attr_privacy"), ("routine_slot", "Has a fixed weekly slot", "planning:.5 habit:.3", "time_fit", .1, None),
    ("festival_spend", "Festival-season spending lift", "family_load:.2 income:.2", "participation", .05, None), ("new_resident", "Recently moved to area", "locality:-.6 age:-.2", "utility", .15, "is_new"),
    ("long_resident", "Long-time resident", "locality:.6 age:.3", "utility", .1, "established"), ("household_decider", "Main household decision-maker", "age:.3 family_load:.3", "participation", .05, None),
    ("kid_activity_need", "Needs activities for children", "family_load:.7", "utility", .1, "attr_family"), ("convenience_need", "Needs convenience above all", "convenience:.6 time_poverty:.3", "utility", .15, "attr_speed"),
    ("experience_seek", "Seeks experiences over goods", "novelty:.4 income:.2", "utility", .1, "attr_ambience"), ("premium_lifestyle", "Premium lifestyle", "income:.5 status:.4", "utility", .2, "premium"),
    ("frugal_lifestyle", "Frugal lifestyle", "price_consc:.6 income:-.3", "utility", .2, "budget"), ("work_hours_long", "Long working hours", "time_poverty:.6", "time_fit", -.1, None),
    ("commute_long", "Long commute", "time_poverty:.4 mobility:.2", "time_fit", -.1, None), ("free_mornings", "Free mornings", "time_poverty:-.3 age:.3", "time_fit", .1, None),
    ("free_evenings", "Free evenings", "time_poverty:-.3 family_load:-.3", "time_fit", .1, None), ("weather_seasonal", "Activity drops in monsoon / summer", "mobility:-.2 health:-.2", "participation", -.05, None),
]:
    P(f"ls_{k}", lbl, LS, "0-1", mech, loads, w=w, feat=feat)

# 15. digital (34)
DG = "digital"
for k, lbl, loads, mech, w, feat in [
    ("smartphone", "Smartphone user", "digital:.8 age:-.3", "awareness", .2, None), ("data_budget", "Mobile data budget", "income:.3 digital:.4", "awareness", .1, None),
    ("maps_search", "Searches places on maps", "digital:.6", "utility", .2, "attr_online"), ("review_reader", "Reads reviews before visiting", "digital:.4 risk_aversion:.3", "utility", .2, "has_reviews"),
    ("aggregator_user", "Uses aggregator apps", "digital:.5 convenience:.3", "utility", .15, "attr_delivery"), ("delivery_user", "Orders delivery", "convenience:.5 digital:.4", "utility", .15, "attr_delivery"),
    ("online_booking", "Books online", "digital:.5 planning:.3", "utility", .15, "attr_booking"), ("social_scroller", "Heavy social-media user", "digital:.6 age:-.4", "awareness", .15, None),
    ("video_consumer", "Short-video consumer", "digital:.5 age:-.5", "awareness", .1, None), ("ad_click", "Clicks ads", "digital:.3 novelty:.3", "awareness", .15, None),
    ("ad_blocker", "Avoids ads", "digital:.5 income:.2", "awareness", -.15, None), ("email_open", "Opens promotional email", "age:.2 planning:.2", "awareness", .05, None),
    ("sms_open", "Reads promotional SMS", "age:.3 digital:-.2", "awareness", .05, None), ("push_optin", "Accepts app notifications", "digital:.4", "awareness", .05, None),
    ("qr_use", "Scans QR codes", "digital:.6", "awareness", .05, None), ("wallet_use", "Uses wallets", "digital:.5", "utility", .08, "attr_digital_pay"),
    ("online_research", "Researches before buying", "planning:.4 digital:.4", "awareness", .1, None), ("photo_sharer", "Posts photos", "digital:.4 status:.3", "social", .1, None),
    ("rating_threshold", "Minimum star rating considered", "risk_aversion:.3 digital:.3", "utility", -.15, "is_new"), ("listing_trust", "Trusts online listings", "digital:.4", "utility", .1, "attr_online"),
    ("digital_literacy", "Digital literacy", "digital:.7 age:-.3", "awareness", .1, None), ("language_english", "Comfortable with English content", "income:.4 age:-.2", "awareness", .05, None),
    ("language_local", "Prefers local-language content", "income:-.3 age:.3", "awareness", .05, None), ("app_installer", "Installs brand apps", "digital:.5 habit:.2", "retention", .05, None),
    ("streaming_user", "Streaming subscriber", "digital:.5 income:.3", "outside", .03, None), ("online_fitness", "Uses online / app alternatives", "digital:.5 time_poverty:.3", "outside", .12, None),
    ("ecommerce_buyer", "Buys online instead of in store", "digital:.6 convenience:.3", "outside", .1, None), ("whatsapp_business", "Messages businesses on WhatsApp", "digital:.4 social:.3", "utility", .08, "attr_booking"),
    ("local_groups_online", "In local online groups", "social:.4 digital:.4", "social", .1, None), ("influencer_trust", "Trusts influencer reviews", "age:-.4 digital:.4", "awareness", .1, None),
    ("privacy_concern", "Online privacy concern", "risk_aversion:.3 age:.2", "awareness", -.05, None), ("deal_apps", "Uses deal / coupon apps", "price_consc:.5 digital:.4", "utility", -.05, "price_rel"),
    ("voice_search", "Uses voice search", "digital:.3 age:.1", "awareness", .03, None), ("night_browsing", "Browses late at night", "digital:.4 age:-.3", "awareness", .03, None),
]:
    P(f"dg_{k}", lbl, DG, "0-1", mech, loads, w=w, feat=feat)

# 16. constraints & context (fills to 615)
CO = "constraints"
for k, lbl, loads, mech, w, feat in [
    ("mobility_impair", "Mobility impairment", "age:.6", "utility", .2, "attr_step_free"), ("safety_concern", "Safety concern on route", "female:.6 risk_aversion:.3", "utility", .2, "attr_safety"),
    ("women_only_pref", "Prefers women-only spaces / hours", "female:1.0", "utility", .15, "attr_women_friendly"), ("chaperone_need", "Needs company to visit", "female:.3 age:.4", "time_fit", -.05, None),
    ("time_window", "Narrow daily time window", "time_poverty:.6", "time_fit", .2, None), ("childcare_constraint", "Childcare constraint", "family_load:.7", "time_fit", .1, None),
    ("budget_cap_hard", "Hard monthly budget cap", "income:-.5 planning:.3", "price", .0, None), ("dress_code_comfort", "Comfort with dress codes", "status:.2", "utility", .02, "attr_privacy"),
    ("language_barrier", "Language barrier with staff", "income:-.3 age:.2", "utility", .05, "attr_staff"), ("hygiene_health_need", "Health condition needing hygiene", "age:.3", "utility", .08, "attr_hygiene"),
    ("noise_sensitivity", "Noise sensitivity", "age:.4", "utility", .05, "attr_quiet"), ("heat_sensitivity", "Heat sensitivity", "age:.3", "utility", .08, "attr_ac"),
    ("crowd_anxiety", "Anxiety in crowds", "risk_aversion:.3 social:-.3", "utility", .1, "attr_crowding"), ("vehicle_parking_need", "Needs vehicle parking", "income:.5 mobility:.4", "utility", .1, "attr_parking"),
    ("guest_policy", "Brings guests", "social:.4", "utility", .03, "attr_community"), ("dietary_religious", "Dietary rules to follow", "family_load:.2", "utility", .1, "attr_veg"),
    ("allergy_need", "Needs allergen information", "health:.2", "utility", .03, "attr_healthy"), ("contract_aversion", "Avoids long contracts", "risk_aversion:.3 planning:-.2", "retention", -.05, None),
    ("id_doc_hassle", "Avoids paperwork / KYC", "digital:-.2 age:.2", "utility", -.03, "attr_booking"), ("weekday_only", "Can only visit on weekdays", "family_load:.3", "time_fit", .05, None),
    ("weekend_only", "Can only visit on weekends", "time_poverty:.5", "time_fit", .1, None), ("mobility_seasonal", "Seasonal travel restriction", "age:.2", "travel", .05, None),
    ("power_backup_need", "Needs power backup", "age:.1", "utility", .03, "attr_amenities"), ("locker_need", "Needs lockers / storage", "time_poverty:.3", "utility", .05, "attr_amenities"),
    ("shower_need", "Needs showers", "time_poverty:.4", "utility", .06, "attr_amenities"), ("female_staff_pref", "Prefers female staff", "female:.8", "utility", .06, "attr_women_friendly"),
    ("trainer_need", "Needs a trainer / guide", "health:-.2 novelty:.3", "utility", .08, "attr_guidance"), ("kid_care_need", "Needs kid-care while visiting", "family_load:.6", "utility", .05, "attr_family"),
    ("pet_restriction", "Needs pet-friendly premises", "family_load:.1", "utility", .03, "attr_pet"), ("late_hours_need", "Needs late hours", "time_poverty:.5 age:-.2", "utility", .15, "late_open"),
    ("early_hours_need", "Needs early hours", "time_poverty:.3 age:.2", "utility", .12, "early_open"), ("weekend_hours_need", "Needs weekend opening", "time_poverty:.4", "utility", .1, "weekend_open"),
    ("long_hours_value", "Values long opening hours", "time_poverty:.4", "utility", .1, "hours_span"), ("marketing_receptive", "Receptive to brand outreach", "novelty:.3 digital:.2", "utility", .1, "marketing"),
    ("quality_premium_need", "Needs top quality", "quality_orient:.6", "utility", .3, "quality_c"),
    ("wifi_need", "Needs Wi-Fi while there", "digital:.5 time_poverty:.2", "utility", .08, "attr_wifi"),
    ("light_need", "Needs bright, open spaces", "health:.2 age:.2", "utility", .04, "attr_light"),
    ("music_aversion", "Dislikes loud music", "age:.5", "utility", -.06, "attr_music"),
    ("seating_need", "Needs comfortable seating", "age:.4", "utility", .06, "attr_comfort"),
    ("consistency_need", "Needs a predictable experience", "risk_aversion:.4 habit:.3", "utility", .08, "attr_consistency"),
    ("variety_need", "Needs wide choice", "novelty:.4", "utility", .08, "attr_variety"),
    ("brand_shy", "Avoids flashy brands", "status:-.4 price_consc:.2", "utility", -.06, "attr_brand"),
    ("cleanliness_need", "Needs visible cleanliness", "quality_orient:.4 female:.2", "utility", .08, "attr_cleanliness"),
    ("staff_interaction_need", "Wants staff interaction", "social:.4 age:.2", "utility", .05, "attr_staff"),
    ("loyalty_points_need", "Wants loyalty points", "price_consc:.3 habit:.3", "utility", .05, "attr_loyalty"),
    ("portion_need", "Needs generous portions / value", "price_consc:.4 age:-.2", "utility", .06, "attr_portion"),
    ("speed_need", "Needs fast service", "time_poverty:.5", "utility", .08, "attr_speed"),
    ("personal_touch_need", "Wants personal attention", "status:.3 age:.2", "utility", .06, "attr_personal"),
    ("punctuality_need", "Needs reliable hours", "planning:.5", "utility", .05, "attr_punctual"),
    ("extras_need", "Wants value-added services", "income:.3", "utility", .04, "attr_extras"),
]:
    P(f"co_{k}", lbl, CO, "0-1", mech, loads, w=w, feat=feat)

assert len(REG) == GENOME_SIZE, f"genome has {len(REG)} parameters, expected {GENOME_SIZE}"
KEYS = [p.key for p in REG]
KI = {k: i for i, k in enumerate(KEYS)}
_GEN = [i for i, p in enumerate(REG) if p.origin == "generated"]
_MECH = np.array([p.mechanism for p in REG])


def registry_public() -> dict:
    by_block, by_mech, by_origin = {}, {}, {}
    for p in REG:
        by_block[p.block] = by_block.get(p.block, 0) + 1
        by_mech[p.mechanism] = by_mech.get(p.mechanism, 0) + 1
        by_origin[p.origin] = by_origin.get(p.origin, 0) + 1
    return {"size": GENOME_SIZE, "blocks": BLOCKS, "by_block": by_block, "by_mechanism": by_mech, "by_origin": by_origin,
            "latents": [{"key": k, "label": lbl} for k, lbl in LATENTS], "params": [p.public() for p in REG],
            "features": FEATURES, "attributes": [{"key": k, "label": lbl} for k, lbl in ATTRS], "channels": [{"key": k, "label": lbl} for k, lbl in CHANNELS]}
