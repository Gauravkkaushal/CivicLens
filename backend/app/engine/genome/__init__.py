"""Agent Genome: a 615-parameter profile for every synthetic agent.

Each synthetic agent carries exactly ``GENOME_SIZE`` (615) parameters. They are
produced in three ways, and every parameter records which:

* ``evidence``  - computed from real local evidence (position drawn from
  WorldPop/OSM population density, distance and travel time to every mapped
  business, competitor rings). These are facts about the *synthetic* agent's
  placement, derived from real geography.
* ``latent``    - 16 correlated latent traits (income, price consciousness,
  time poverty, ...). Drawn from a documented correlation matrix and
  *conditioned* on the agent's age and income segment (conditional Gaussian).
* ``generated`` - the remaining parameters, each a documented function of the
  latent traits and observed covariates plus idiosyncratic noise:
  ``x = mu + loadings . z + sd * eps`` then a bounded transform.

Every parameter has a ``mechanism`` that says how it enters the simulation:
``utility`` (a term of the random-utility choice), ``price``, ``travel``,
``time_fit``, ``expectation`` (penalty when a business falls below what the
agent expects), ``participation`` (being in the market at all), ``outside``
(attractiveness of buying nothing / a substitute), ``awareness``, ``social``
(word of mouth), ``retention`` (habit, churn, switching), ``noise`` (choice
randomness), or ``placement``. No parameter is decorative.

All values are SYNTHETIC. Distributions and loadings are modelling assumptions,
not measurements of real people. See docs/GENOME.md.

The code is split into three modules, re-exported here so ``from app.engine import genome as gm``
keeps working:

* ``space``    - latent traits, business features, channels, categories, travel modes
* ``registry`` - the parameter registry (``REG``, ``KEYS``, ``KI``, ``BLOCKS``)
* ``model``    - generation, utility assembly, explanations and the audit
"""

from .space import (  # noqa: F401
    AK,
    ATTRS,
    CAT,
    CATEGORIES,
    CHANNELS,
    CI,
    COLS,
    CORR,
    COVS,
    DEFAULT_HOURS,
    FEATURES,
    FI,
    GENOME_SIZE,
    LAT,
    LATENTS,
    MODES,
    MODE_BASE_SHARES,
    NL,
    _CAT_ROLE,
    _MIX,
    _PAIRS,
    _REL,
    _SEG_INCOME,
    _corr,
)
from .registry import (  # noqa: F401
    B,
    BLOCKS,
    CO,
    DG,
    E,
    KEYS,
    KI,
    LS,
    M,
    P,
    Param,
    R,
    REG,
    S,
    _CH_LOAD,
    _GEN,
    _L,
    _MECH,
    _WD,
    _WE,
    registry_public,
)
from .model import (  # noqa: F401
    CHANNEL_GROUPS,
    EXPLICIT,
    EXP_IDX,
    Genome,
    IMP_IDX,
    POSITION_ATTRS,
    UTIL_IDX,
    UtilityParts,
    _LM,
    _MECH_INDEXED,
    _MU,
    _SD,
    _TRUST_FEATS,
    _loading_matrix,
    _transform,
    _zcols,
    assemble_utility,
    audit,
    business_features,
    channel_awareness,
    explain,
    generate,
    mech_index,
    month_now,
    outside_substitutes,
    parse_hours,
    participation_index,
    percentiles,
    relevance,
)

__all__ = ["GENOME_SIZE", "REG", "KEYS", "KI", "generate", "assemble_utility", "business_features", "explain", "percentiles",
           "channel_awareness", "participation_index", "outside_substitutes", "registry_public", "MODES", "mech_index", "parse_hours",
           "month_now", "CHANNEL_GROUPS"]
