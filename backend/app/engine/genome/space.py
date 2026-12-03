"""Latent traits, business feature space, channels, categories and travel modes.

Part of the agent genome; see ``app/engine/genome/__init__.py`` and docs/GENOME.md.
"""
from __future__ import annotations


import numpy as np

GENOME_SIZE = 615

# ---------------------------------------------------------------- latent structure
LATENTS = [
    ("income", "Income / purchasing power"), ("price_consc", "Price consciousness"), ("quality_orient", "Quality orientation"),
    ("convenience", "Convenience orientation"), ("novelty", "Novelty seeking"), ("social", "Social connectedness"),
    ("digital", "Digital nativity"), ("health", "Health & wellness orientation"), ("status", "Status orientation"),
    ("time_poverty", "Time poverty"), ("habit", "Habit strength"), ("risk_aversion", "Risk aversion"),
    ("family_load", "Family / care load"), ("mobility", "Personal mobility"), ("locality", "Neighbourhood attachment"),
    ("planning", "Planning orientation"),
]
LAT = {k: i for i, (k, _) in enumerate(LATENTS)}
NL = len(LATENTS)
# extra observed covariates appended after latents in the design matrix
COVS = ["age", "female", "density"]
COLS = [k for k, _ in LATENTS] + COVS + ["age_obs"]
CI = {k: i for i, k in enumerate(COLS)}

# Correlations among latent traits and the observed age z-score (assumptions, documented).
_PAIRS = {
    ("income", "price_consc"): -0.50, ("income", "status"): 0.45, ("income", "quality_orient"): 0.35, ("income", "mobility"): 0.40,
    ("income", "digital"): 0.20, ("income", "planning"): 0.15, ("age_obs", "digital"): -0.50, ("age_obs", "novelty"): -0.35,
    ("age_obs", "habit"): 0.30, ("age_obs", "risk_aversion"): 0.30, ("age_obs", "family_load"): 0.30, ("age_obs", "mobility"): -0.20,
    ("age_obs", "health"): 0.10, ("age_obs", "locality"): 0.25, ("family_load", "time_poverty"): 0.40, ("time_poverty", "convenience"): 0.50,
    ("social", "novelty"): 0.25, ("social", "digital"): 0.30, ("status", "quality_orient"): 0.40, ("status", "novelty"): 0.20,
    ("price_consc", "habit"): 0.15, ("risk_aversion", "habit"): 0.35, ("risk_aversion", "novelty"): -0.40, ("locality", "habit"): 0.30,
    ("locality", "mobility"): -0.25, ("planning", "risk_aversion"): 0.25, ("health", "quality_orient"): 0.20, ("convenience", "mobility"): -0.10,
    ("income", "time_poverty"): 0.15, ("digital", "novelty"): 0.25, ("price_consc", "planning"): 0.20, ("social", "status"): 0.15,
}
_SEG_INCOME = {"budget": -0.85, "mainstream": 0.15, "premium": 1.25}


def _corr() -> np.ndarray:
    keys = [k for k, _ in LATENTS] + ["age_obs", "income_obs"]
    idx = {k: i for i, k in enumerate(keys)}
    R = np.eye(len(keys))
    for (a, b), r in _PAIRS.items():
        R[idx[a], idx[b]] = R[idx[b], idx[a]] = r
    # income_obs is the segment-implied income signal: strongly tied to latent income
    R[idx["income"], idx["income_obs"]] = R[idx["income_obs"], idx["income"]] = 0.8
    w, v = np.linalg.eigh(R)
    w = np.clip(w, 0.05, None)
    R = v @ np.diag(w) @ v.T
    d = np.sqrt(np.diag(R))
    return R / d[:, None] / d[None, :]


CORR = _corr()

# ---------------------------------------------------------------- business feature space
ATTRS = [
    ("cleanliness", "Cleanliness"), ("staff", "Staff friendliness"), ("wait", "Short waiting time"), ("parking", "Parking availability"),
    ("ac", "Air conditioning / climate"), ("ambience", "Ambience & décor"), ("hygiene", "Hygiene standards"), ("brand", "Brand reputation"),
    ("variety", "Variety / range"), ("speed", "Speed of service"), ("safety", "Safety of premises & route"), ("women_friendly", "Women-friendly environment"),
    ("step_free", "Step-free accessibility"), ("wifi", "Wi-Fi / connectivity"), ("digital_pay", "Digital payments (UPI/cards)"), ("loyalty", "Loyalty programme"),
    ("trial", "Free trial / intro offer"), ("personal", "Personalisation"), ("expertise", "Staff expertise"), ("core_quality", "Core product / equipment quality"),
    ("crowding", "Low crowding"), ("music", "Music / atmosphere"), ("light", "Natural light & space"), ("family", "Family / kid friendly"),
    ("pet", "Pet friendly"), ("veg", "Vegetarian / dietary options"), ("healthy", "Healthy options"), ("portion", "Portion / value size"),
    ("consistency", "Consistency"), ("booking", "Ease of booking / ordering"), ("delivery", "Delivery / home service"), ("online", "Online presence & listings"),
    ("community", "Community feel"), ("privacy", "Privacy"), ("quiet", "Low noise"), ("comfort", "Seating / comfort"),
    ("amenities", "Lockers, showers & amenities"), ("guidance", "Trainer / advisor availability"), ("punctual", "Opens on time, reliable hours"), ("extras", "Value-added services"),
]
AK = {k: i for i, (k, _) in enumerate(ATTRS)}
# attribute relevance by archetype (1 = core, 0.5 = secondary, 0.15 = marginal)
_REL = {
    "membership": "core_quality amenities guidance crowding cleanliness hygiene community trial ac safety women_friendly parking punctual personal expertise",
    "dine_in": "ambience core_quality cleanliness hygiene veg comfort wifi music staff wait portion family consistency parking ac",
    "takeaway": "speed delivery core_quality portion consistency hygiene digital_pay booking online veg healthy wait",
    "retail": "variety parking digital_pay speed staff brand wait delivery online consistency safety extras",
    "appointment": "expertise booking wait hygiene personal privacy staff punctual consistency cleanliness women_friendly comfort",
    "lodging": "cleanliness safety comfort quiet wifi ac staff hygiene brand privacy online booking parking amenities",
}
FEATURES = ["inside", "is_new", "established", "has_reviews", "price_rel", "quality_c", "premium", "budget", "marketing",
            "hours_span", "late_open", "early_open", "weekend_open"] + [f"attr_{k}" for k, _ in ATTRS]
FI = {k: i for i, k in enumerate(FEATURES)}

DEFAULT_HOURS = {"membership": (5, 23), "dine_in": (8, 23), "takeaway": (11, 23), "retail": (9, 22), "appointment": (10, 20), "lodging": (0, 24)}

CHANNELS = [
    ("search", "Search & maps"), ("instagram", "Instagram"), ("whatsapp", "WhatsApp groups"), ("youtube", "YouTube"),
    ("facebook", "Facebook"), ("aggregator", "Aggregator apps"), ("reviews", "Review platforms"), ("signage", "Storefront signage"),
    ("flyers", "Flyers & print"), ("newspaper", "Local newspaper"), ("radio", "FM radio"), ("outdoor", "Hoardings / outdoor"),
    ("events", "Local events"), ("referral", "Referral offers"), ("wom", "Word of mouth"), ("influencer", "Local influencers"),
]
# share of marketing budget per channel by archetype (assumption). Missing channels get 0.02.
_MIX = {
    "membership": {"instagram": .22, "search": .18, "flyers": .12, "signage": .10, "referral": .12, "whatsapp": .08, "influencer": .08, "events": .06, "youtube": .04},
    "dine_in": {"instagram": .24, "aggregator": .18, "search": .14, "reviews": .12, "influencer": .10, "signage": .08, "whatsapp": .06, "flyers": .04},
    "takeaway": {"aggregator": .36, "instagram": .16, "search": .12, "reviews": .10, "flyers": .08, "whatsapp": .08, "signage": .05},
    "retail": {"search": .20, "signage": .16, "flyers": .14, "whatsapp": .12, "instagram": .10, "newspaper": .06, "outdoor": .08, "facebook": .06},
    "appointment": {"search": .26, "reviews": .18, "instagram": .14, "whatsapp": .12, "referral": .12, "signage": .06},
    "lodging": {"aggregator": .40, "search": .20, "reviews": .18, "instagram": .08, "facebook": .04},
}

CATEGORIES = [
    "gym", "yoga", "home_fitness", "sports_club", "dance", "martial_arts", "swimming", "running_club", "cafe", "restaurant", "street_food",
    "fast_food", "bakery", "cloud_kitchen", "grocery", "pharmacy", "apparel", "electronics", "salon", "spa", "clinic", "dental",
    "coaching", "tuition", "coworking", "hotel", "homestay", "cinema", "gaming", "bookstore", "pet_care", "laundry", "repair",
    "supplements", "health_food", "sportswear", "physio", "beauty_products", "online_shopping", "food_delivery",
]
CAT = {k: i for i, k in enumerate(CATEGORIES)}
# per archetype: (focal categories -> participation), (substitutes -> outside option), (complements -> participation)
_CAT_ROLE = {
    "membership": ("gym coworking coaching", "yoga home_fitness sports_club dance martial_arts swimming running_club", "supplements health_food sportswear physio"),
    "dine_in": ("cafe restaurant", "street_food fast_food food_delivery cloud_kitchen bakery", "cinema bookstore gaming"),
    "takeaway": ("fast_food cloud_kitchen bakery food_delivery", "restaurant cafe street_food grocery", "gaming cinema"),
    "retail": ("grocery apparel electronics pharmacy", "online_shopping", "beauty_products sportswear"),
    "appointment": ("salon spa clinic dental physio tuition", "beauty_products online_shopping", "pharmacy health_food"),
    "lodging": ("hotel homestay", "coworking", "restaurant cinema"),
}

# Baseline mode shares (walk, two-wheeler, car, auto, bus, metro, cycle). Walk 28.3% and two-wheeler 42.6% are the
# national shares of work trips in MoSPI's National Household Travel Survey 2025-26; the remaining 29.1% is split
# across the other modes in the previous assumed proportions (8:10:12:5:5) - those five are assumptions.
MODE_BASE_SHARES = np.array([0.283, 0.426] + [0.291 * w / 40 for w in (8, 10, 12, 5, 5)])
MODES = [("walk", 4.5, 0.55), ("two_wheeler", 18.0, 1.25), ("car", 16.0, 1.4), ("auto", 14.0, 1.1), ("bus", 11.0, 0.95), ("metro", 25.0, 1.2), ("cycle", 10.0, 0.8)]
