"""Empirical phonotactics: Model B/C scoring, donor-doculect envelopes, exact FFBS sampler, and cluster tension.

Implements:
- Shared 28-feature bilinear + relational feature basis ``psi_ctx(x, y)`` with explicit
  blind-spot fixes (onset liquid/nasal-to-obstruent & nasal-nasal penalties; coda
  obstruent/affricate-to-sonorant penalties; position-split ``onset_ccc`` / ``medial_ccc`` /
  ``coda_ccc`` contour features).
- Pure-NumPy L-BFGS solver for strictly convex weighted MaxEnt logistic regression
  targeting within-doculect ``log(O_w / E_within)`` (used offline in ``compile_all_priors.py``).
- Stratified empirical donor-doculect structural envelope selection (zero hand-crafted
  parametric weight profiles; coarse structural filtering per named preset).
- Exact 1D chain Forward-Filtering Backward-Sampling (FFBS) multiplying positional unigrams
  (masked by donor coda/onset licensing) with ``Model C`` pairwise potentials, coupled with
  exact accept/reject (no SIR) for non-adjacent ``C1VC2`` OCP-Place, ``V1...V2`` vowel
  harmony, position-specific ``CCC`` contour, and ``find_phonotactic_violations == ()``.
- Live-lexicon cluster-tension measurement for Track-A state-dependent repair hazard boosts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Final

import numpy as np

from conlang_cognate_generation.phonology.features import (
    ALL_BIPA_SEGMENTS,
    BIPA_INVENTORY,
    FEATURE_NAMES,
    canonicalize_bipa_token,
    get_feature_vector,
    is_known_bipa_segment,
)
from conlang_cognate_generation.phonology.syllable import (
    DEFAULT_MEDIAL_GLIDES,
    SyllabificationGrammar,
    find_phonotactic_violations,
    is_skeleton_licit_for_grammar,
    sonority_rank,
    syllabify_word,
)
from conlang_cognate_generation.schemas.common import PresetName
from conlang_cognate_generation.schemas.config import SimulationConfig
from conlang_cognate_generation.schemas.word_state import SegSlot, WordForm

PHONOTACTIC_CONTEXTS: Final[tuple[str, ...]] = (
    "onset_CC",
    "medial_CC",
    "coda_CC",
    "CV",
    "VC",
    "VV",
)

LARYNGEAL_SYMBOLS: Final[frozenset[str]] = frozenset({"h", "ɦ", "ʔ"})
SINOSPHERE_ALLOWED_CODAS: Final[frozenset[str]] = frozenset(
    {"m", "n", "ŋ", "p", "t", "k", "ʔ", "j", "w"}
)

# Split prenasalized and voiceless-sonorant onset digraphs that are transcription artifacts
# of single-token BIPA segments (ᵐb, ⁿd, ᵑg, m̥, n̥, l̥, r̥, etc.) in raw Lexibank wordlists.
SPLIT_ONSET_DIGRAPH_ARTIFACTS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("m", "b"),
        ("m", "p"),
        ("n", "d"),
        ("n", "t"),
        ("n", "dz"),
        ("n", "dʒ"),
        ("n", "ts"),
        ("n", "tʃ"),
        ("ŋ", "g"),
        ("ŋ", "k"),
        ("ɲ", "ɟ"),
        ("ɲ", "c"),
        ("ɲ", "dʒ"),
        ("ɲ", "tʃ"),
        ("h", "m"),
        ("h", "n"),
        ("h", "ŋ"),
        ("h", "ɲ"),
        ("h", "l"),
        ("h", "r"),
        ("h", "w"),
        ("h", "j"),
    }
)

ONSET_CLUSTER_CLASSES: Final[tuple[str, ...]] = (
    "obstruent_liquid",
    "obstruent_glide",
    "sibilant_stop",
    "other_rising_cc",
    "other_cc",
)

CODA_SINGLE_CLASSES: Final[tuple[str, ...]] = (
    "open_only",
    "nasal_only",
    "nasal_or_voiceless_stop",
    "sonorant_only",
    "single_c",
)

CODA_CLUSTER_CLASSES: Final[tuple[str, ...]] = (
    "falling_cc",
    "sibilant_appendix_cc",
)

CC_REL_NAMES: Final[tuple[str, ...]] = (
    "nc_hom",
    "nc_het",
    "obs_voice_agree",
    "obs_voice_clash",
    "obs_spread_clash",
    "stop_stop_hom_nonid",
    "stop_stop_het",
    "cor_stop_lat",
    "noncor_stop_lat",
    "cor_stop_rhotic",
    "noncor_stop_rhotic",
    "cor_fric_lat",
    "nas_lat",
    "sib_stop",
    "sib_aff",
    "sib_fric",
    "sib_son",
    "sib_rhotic",
    "lar_x",
    "lar_y",
    "lar_lar",
    "geminate",
    "near_id_same_pm",
    "son_delta_pos",
    "son_delta_neg",
    "son_plateau",
    "son_reversal",
    "nas_nas",
    "stop_nas",
    "obs_glide",
    "glide_obs",
    "glide_glide",
    "liq_liq",
    "fric_stop",
    "stop_fric",
    "aff_x",
    "aff_y",
    "same_place_nonid",
    "diff_place",
    "hom_place_obs_obs",
    "obs_rhotic_noncor",
    "obs_lat_noncor",
    "fric_son",
    "son_fric",
    # Explicit blind-spot fixes:
    "liq_to_obs",
    "nas_to_obs",
    "obs_or_aff_to_son",
    "aff_to_son",
)

CV_REL_NAMES: Final[tuple[str, ...]] = (
    "glide_high_same_back",
    "glide_high_diff_back",
    "glide_low_mid",
    "glide_round_clash",
    "lab_round",
    "lab_unround",
    "cor_front",
    "cor_back",
    "dor_front",
    "dor_back",
    "lar_v",
    "nas_nasv",
    "pal_front",
    "lab_vel_back",
)

VV_REL_NAMES: Final[tuple[str, ...]] = (
    "identical_VV",
    "same_height",
    "falling_height",
    "rising_height",
    "same_back",
    "diff_back",
    "same_round",
    "back_round_clash",
    "high_high",
    "mid_mid",
    "low_low",
    "height_dist",
    "nas_agree",
    "long_any",
    "low_to_high_front",
    "low_to_high_back",
)

CCC_FEAT_NAMES: Final[tuple[str, ...]] = (
    "s_stop_liq",
    "non_s_trough",
    "son_peak",
    "has_laryngeal",
    "two_nas_or_aff",
    "has_voice_clash",
)


def rel_names_for_ctx(ctx: str) -> tuple[str, ...]:
    """Return ordered relational feature names for a transition context."""
    if ctx in ("onset_CC", "medial_CC", "coda_CC"):
        return CC_REL_NAMES
    if ctx in ("CV", "VC"):
        return CV_REL_NAMES
    return VV_REL_NAMES


def build_phi_matrix(sym_list: Sequence[str]) -> np.ndarray:
    """Build ``(N_syms, 28)`` ternary feature encoding mapping ``{'-': -1, '0': 0, '+': +1}``."""
    val_map = {"-": -1.0, "0": 0.0, "+": 1.0}
    phi = np.zeros((len(sym_list), len(FEATURE_NAMES)), dtype=np.float64)
    for i, s in enumerate(sym_list):
        fv = BIPA_INVENTORY.get(s) or get_feature_vector(s)
        for j, v in enumerate(fv.values):
            phi[i, j] = val_map[v]
    return phi


def compute_symbol_props(sym_list: Sequence[str]) -> dict[str, Any]:
    """Precompute fast integer/string articulatory properties for a list of BIPA symbols."""
    n = len(sym_list)
    place: list[str] = []
    manner: list[str] = []
    son = np.zeros(n, dtype=np.float64)
    voice = np.zeros(n, dtype=np.int8)
    spread = np.zeros(n, dtype=np.int8)
    lat = np.zeros(n, dtype=np.int8)
    vib = np.zeros(n, dtype=np.int8)
    strid = np.zeros(n, dtype=np.int8)
    nas = np.zeros(n, dtype=np.int8)
    lng = np.zeros(n, dtype=np.int8)
    high = np.zeros(n, dtype=np.int8)
    low = np.zeros(n, dtype=np.int8)
    back = np.zeros(n, dtype=np.int8)
    rnd = np.zeros(n, dtype=np.int8)
    is_vowel = np.zeros(n, dtype=bool)

    for i, s in enumerate(sym_list):
        fv = BIPA_INVENTORY.get(s) or get_feature_vector(s)
        ps: list[str] = []
        if fv["labial"] == "+":
            ps.append("LAB")
        if fv["coronal"] == "+":
            ps.append("COR")
        if fv["dorsal"] == "+":
            ps.append("DOR")
        if fv["pharyngeal"] == "+":
            ps.append("PHA")
        place.append("+".join(ps) if ps else "LAR")
        if fv["syllabic"] == "+":
            manner.append("V")
            is_vowel[i] = True
        elif fv["sonorant"] == "+":
            if fv["consonantal"] == "-":
                manner.append("G")
            elif fv["nasal"] == "+":
                manner.append("N")
            else:
                manner.append("L")
        elif fv["consonantal"] == "-":
            manner.append("H")
        elif fv["continuant"] == "+":
            manner.append("F")
        elif fv["delayed_release"] == "+":
            manner.append("A")
        else:
            manner.append("P")
        son[i] = float(sonority_rank(s))
        voice[i] = 1 if fv["voice"] == "+" else -1
        spread[i] = 1 if fv["spread_glottis"] == "+" else 0
        lat[i] = 1 if fv["lateral"] == "+" else 0
        vib[i] = 1 if fv["vibrant"] == "+" else 0
        strid[i] = 1 if fv["strident"] == "+" else 0
        nas[i] = 1 if fv["nasal"] == "+" else 0
        lng[i] = 1 if fv["long"] == "+" else 0
        high[i] = 1 if fv["high"] == "+" else 0
        low[i] = 1 if fv["low"] == "+" else 0
        back[i] = 1 if fv["back"] == "+" else (-1 if fv["back"] == "-" else 0)
        rnd[i] = 1 if fv["round"] == "+" else 0

    return {
        "place": place,
        "manner": manner,
        "son": son,
        "voice": voice,
        "spread": spread,
        "lat": lat,
        "vib": vib,
        "strid": strid,
        "nas": nas,
        "lng": lng,
        "high": high,
        "low": low,
        "back": back,
        "rnd": rnd,
        "is_vowel": is_vowel,
    }


def compute_psi_pair(ctx: str, x: int, y: int, props: Mapping[str, Any]) -> np.ndarray:
    """Compute structured relational feature vector ``psi_ctx(x, y)``."""
    pl = props["place"]
    mn = props["manner"]
    px, py = pl[x], pl[y]
    mx, my = mn[x], mn[y]
    single_x = px in ("LAB", "COR", "DOR")
    single_y = py in ("LAB", "COR", "DOR")
    same_p = single_x and single_y and (px == py)
    diff_p = single_x and single_y and (px != py)

    if ctx in ("onset_CC", "medial_CC", "coda_CC"):
        v = np.zeros(len(CC_REL_NAMES), dtype=np.float64)
        obs_x = mx in ("P", "F", "A")
        obs_y = my in ("P", "F", "A")
        son_y_cons = my in ("N", "L", "G")
        sib_x = mx == "F" and px == "COR" and props["strid"][x] == 1
        rhot_y = my == "L" and props["lat"][y] == 0
        lat_y = my == "L" and props["lat"][y] == 1
        if mx == "N" and obs_y:
            if same_p:
                v[0] = 1.0
            elif diff_p:
                v[1] = 1.0
        if obs_x and obs_y:
            if props["voice"][x] == props["voice"][y]:
                v[2] = 1.0
            else:
                v[3] = 1.0
            if props["spread"][x] != props["spread"][y]:
                v[4] = 1.0
        if mx == "P" and my == "P":
            if x != y and same_p:
                v[5] = 1.0
            elif diff_p:
                v[6] = 1.0
        if mx == "P" and lat_y:
            if px == "COR":
                v[7] = 1.0
            elif px in ("LAB", "DOR"):
                v[8] = 1.0
        if mx == "P" and rhot_y:
            if px == "COR":
                v[9] = 1.0
            elif px in ("LAB", "DOR"):
                v[10] = 1.0
        if mx == "F" and px == "COR" and lat_y:
            v[11] = 1.0
        if mx == "N" and lat_y:
            v[12] = 1.0
        if sib_x and my == "P":
            v[13] = 1.0
        if sib_x and my == "A":
            v[14] = 1.0
        if sib_x and my == "F":
            v[15] = 1.0
        if sib_x and son_y_cons:
            v[16] = 1.0
        if sib_x and rhot_y:
            v[17] = 1.0
        if mx == "H":
            v[18] = 1.0
        if my == "H":
            v[19] = 1.0
        if mx == "H" and my == "H":
            v[20] = 1.0
        if x == y:
            v[21] = 1.0
        if x != y and same_p and mx == my:
            v[22] = 1.0
        sd = (props["son"][y] - props["son"][x]) / 6.0
        if sd > 0:
            v[23] = sd
        elif sd < 0:
            v[24] = -sd
        else:
            if x != y:
                v[25] = 1.0
        if props["son"][x] > props["son"][y]:
            v[26] = 1.0
        if mx == "N" and my == "N":
            v[27] = 1.0
        if mx == "P" and my == "N":
            v[28] = 1.0
        if obs_x and my == "G":
            v[29] = 1.0
        if mx == "G" and obs_y:
            v[30] = 1.0
        if mx == "G" and my == "G":
            v[31] = 1.0
        if mx == "L" and my == "L":
            v[32] = 1.0
        if mx == "F" and my == "P":
            v[33] = 1.0
        if mx == "P" and my == "F":
            v[34] = 1.0
        if mx == "A":
            v[35] = 1.0
        if my == "A":
            v[36] = 1.0
        if x != y and same_p:
            v[37] = 1.0
        if diff_p:
            v[38] = 1.0
        if obs_x and obs_y and same_p and x != y:
            v[39] = 1.0
        if mx == "F" and rhot_y and px in ("LAB", "DOR"):
            v[40] = 1.0
        if mx == "F" and lat_y and px in ("LAB", "DOR"):
            v[41] = 1.0
        if mx == "F" and son_y_cons:
            v[42] = 1.0
        if mx in ("N", "L", "G") and my == "F":
            v[43] = 1.0
        # Explicit blind-spot features:
        if mx == "L" and obs_y:
            v[44] = 1.0
        if mx == "N" and obs_y:
            v[45] = 1.0
        if obs_x and son_y_cons:
            v[46] = 1.0
        if mx == "A" and son_y_cons:
            v[47] = 1.0
        return v

    if ctx in ("CV", "VC"):
        c, vw = (x, y) if ctx == "CV" else (y, x)
        v = np.zeros(len(CV_REL_NAMES), dtype=np.float64)
        mc = mn[c]
        pc = pl[c]
        if mc == "G":
            if props["high"][vw] == 1:
                if props["back"][c] != 0 and props["back"][c] == props["back"][vw]:
                    v[0] = 1.0
                elif (
                    props["back"][c] != 0
                    and props["back"][vw] != 0
                    and props["back"][c] != props["back"][vw]
                ):
                    v[1] = 1.0
            else:
                v[2] = 1.0
            if props["rnd"][c] != props["rnd"][vw] and props["high"][vw] == 1:
                v[3] = 1.0
        if pc == "LAB":
            if props["rnd"][vw] == 1:
                v[4] = 1.0
            else:
                v[5] = 1.0
        if pc == "COR":
            if props["back"][vw] == -1:
                v[6] = 1.0
            elif props["back"][vw] == 1:
                v[7] = 1.0
        if pc == "DOR":
            if props["back"][vw] == -1:
                v[8] = 1.0
            elif props["back"][vw] == 1:
                v[9] = 1.0
        if mc == "H":
            v[10] = 1.0
        if mc == "N" and props["nas"][vw] == 1:
            v[11] = 1.0
        if props["high"][c] == 1 and props["back"][c] == -1 and props["back"][vw] == -1:
            v[12] = 1.0
        if props["rnd"][c] == 1 and props["back"][vw] == 1:
            v[13] = 1.0
        return v

    # VV
    v = np.zeros(len(VV_REL_NAMES), dtype=np.float64)
    hx = 2 if props["high"][x] == 1 else (0 if props["low"][x] == 1 else 1)
    hy = 2 if props["high"][y] == 1 else (0 if props["low"][y] == 1 else 1)
    if x == y:
        v[0] = 1.0
    if hx == hy:
        v[1] = 1.0
    if hx < hy:
        v[2] = 1.0
    if hx > hy:
        v[3] = 1.0
    bx, by = props["back"][x], props["back"][y]
    if bx != 0 and by != 0:
        if bx == by:
            v[4] = 1.0
        else:
            v[5] = 1.0
    if props["rnd"][x] == props["rnd"][y]:
        v[6] = 1.0
    if bx == 1 and by == 1 and props["rnd"][x] != props["rnd"][y]:
        v[7] = 1.0
    if hx == 2 and hy == 2:
        v[8] = 1.0
    if hx == 1 and hy == 1:
        v[9] = 1.0
    if hx == 0 and hy == 0:
        v[10] = 1.0
    v[11] = abs(hx - hy) / 2.0
    if props["nas"][x] == props["nas"][y]:
        v[12] = 1.0
    if props["lng"][x] == 1 or props["lng"][y] == 1:
        v[13] = 1.0
    if hx == 0 and hy == 2 and by == -1:
        v[14] = 1.0
    if hx == 0 and hy == 2 and by == 1:
        v[15] = 1.0
    return v


def compute_psi_batch(
    ctx: str,
    xs: np.ndarray,
    ys: np.ndarray,
    props: Mapping[str, Any],
) -> np.ndarray:
    """Compute ``(M, R)`` relational feature matrix for index arrays ``xs``, ``ys``."""
    n_rel = len(rel_names_for_ctx(ctx))
    out = np.empty((len(xs), n_rel), dtype=np.float64)
    xl = xs.tolist()
    yl = ys.tolist()
    for i in range(len(xl)):
        out[i] = compute_psi_pair(ctx, xl[i], yl[i], props)
    return out


def compute_ccc_features(triple: Sequence[int], props: Mapping[str, Any]) -> np.ndarray:
    """Compute 6-element CCC shape feature vector for a 3-consonant triple ``(a, b, c)``."""
    f = np.zeros(len(CCC_FEAT_NAMES), dtype=np.float64)
    a, b, c = triple[0], triple[1], triple[2]
    sa, sb, sc = props["son"][a], props["son"][b], props["son"][c]
    ma, mb, mc = props["manner"][a], props["manner"][b], props["manner"][c]
    sib_a = ma == "F" and props["place"][a] == "COR" and props["strid"][a] == 1
    if sib_a and mb == "P" and mc in ("L", "G"):
        f[0] = 1.0
    if sb < sa and sb < sc and not (sib_a and mb == "P" and mc in ("L", "G")):
        f[1] = 1.0
    if sb > sa and sb > sc:
        f[2] = 1.0
    if "H" in (ma, mb, mc):
        f[3] = 1.0
    if sum(1 for m in (ma, mb, mc) if m == "N") >= 2 or sum(
        1 for m in (ma, mb, mc) if m == "A"
    ) >= 2:
        f[4] = 1.0
    obs = ("P", "F", "A")
    if (ma in obs and mb in obs and props["voice"][a] != props["voice"][b]) or (
        mb in obs and mc in obs and props["voice"][b] != props["voice"][c]
    ):
        f[5] = 1.0
    return f


def classify_onset_cc(x: int, y: int, props: Mapping[str, Any]) -> str:
    """Classify an onset ``#C1 C2`` pair into one of the 5 coarse donor onset classes."""
    mx, my = props["manner"][x], props["manner"][y]
    obs_x = mx in ("P", "F", "A")
    if obs_x and my == "L":
        return "obstruent_liquid"
    if obs_x and my == "G":
        return "obstruent_glide"
    sib_x = mx == "F" and props["place"][x] == "COR" and props["strid"][x] == 1 and props["voice"][x] == -1
    if sib_x and my == "P":
        return "sibilant_stop"
    if props["son"][y] - props["son"][x] >= 2:
        return "other_rising_cc"
    return "other_cc"


def classify_coda_cc(x: int, y: int, props: Mapping[str, Any]) -> str:
    """Classify a coda ``C1 C2#`` pair into ``falling_cc``, ``sibilant_appendix_cc``, or ``other_coda_cc``."""
    mx, my = props["manner"][x], props["manner"][y]
    sib_x = mx == "F" and props["place"][x] == "COR" and props["strid"][x] == 1 and props["voice"][x] == -1
    sib_y = my == "F" and props["place"][y] == "COR" and props["strid"][y] == 1 and props["voice"][y] == -1
    if (sib_x and my == "P") or (mx == "P" and sib_y):
        return "sibilant_appendix_cc"
    if props["son"][x] > props["son"][y]:
        return "falling_cc"
    return "other_coda_cc"


def is_coda_consonant_licensed(
    sym_idx: int,
    coda_classes: Sequence[str],
    props: Mapping[str, Any],
    *,
    sym_list: Sequence[str] | None = None,
) -> bool:
    """Return True iff consonant ``sym_idx`` is licensed as a single coda under ``coda_classes``."""
    if not coda_classes or "single_c" in coda_classes:
        return True
    if "open_only" in coda_classes and len(coda_classes) == 1:
        return False
    if "sinosphere_coda" in coda_classes:
        if sym_list is not None:
            sym = sym_list[sym_idx]
            if sym in SINOSPHERE_ALLOWED_CODAS:
                return True
            return False
        m = props["manner"][sym_idx]
        if m in ("N", "G"):
            return True
        if m == "P" and props["voice"][sym_idx] == -1 and props["spread"][sym_idx] == 0:
            return True
        return False
    m = props["manner"][sym_idx]
    if "sonorant_only" in coda_classes and m in ("N", "L", "G"):
        return True
    if "nasal_only" in coda_classes and m == "N":
        return True
    if "nasal_or_voiceless_stop" in coda_classes:
        if m == "N":
            return True
        if m == "P" and props["voice"][sym_idx] == -1 and props["spread"][sym_idx] == 0:
            if sym_list is not None:
                fv = BIPA_INVENTORY.get(sym_list[sym_idx])
                if fv is not None and (fv["constricted_glottis"] == "+" or fv["breathy"] == "+" or fv["creaky"] == "+"):
                    return False
            return True
        if m == "H":
            return True
    return False


# ---------------------------------------------------------------------------
# Pure-NumPy L-BFGS Solver (Zero scipy) for Offline Priors Compilation
# ---------------------------------------------------------------------------


def lbfgs_minimize(
    fun_grad: Any,
    x0: np.ndarray,
    *,
    m: int = 12,
    maxiter: int = 120,
    gtol: float = 1e-6,
) -> np.ndarray:
    """Pure-NumPy two-loop L-BFGS with Armijo backtracking line search."""
    x = x0.copy()
    f, g = fun_grad(x)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for _ in range(maxiter):
        if float(np.max(np.abs(g))) < gtol:
            break
        q = g.copy()
        k = len(s_hist)
        alphas = [0.0] * k
        for i in range(k - 1, -1, -1):
            a = rho_hist[i] * float(np.dot(s_hist[i], q))
            alphas[i] = a
            q -= a * y_hist[i]
        if k > 0:
            gamma = float(np.dot(s_hist[-1], y_hist[-1])) / max(
                float(np.dot(y_hist[-1], y_hist[-1])), 1e-18
            )
            r = gamma * q
        else:
            r = q / max(float(np.linalg.norm(q)), 1.0)
        for i in range(k):
            beta = rho_hist[i] * float(np.dot(y_hist[i], r))
            r += s_hist[i] * (alphas[i] - beta)
        d = -r
        dg = float(np.dot(g, d))
        if dg >= 0.0:
            d = -g
            dg = float(np.dot(g, d))

        step = 1.0
        xn = x
        fn = f
        gn = g
        accepted = False
        for _ in range(25):
            xn = x + step * d
            fn, gn = fun_grad(xn)
            if fn <= f + 1e-4 * step * dg:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        s = xn - x
        y = gn - g
        sy = float(np.dot(s, y))
        if sy > 1e-14:
            if len(s_hist) == m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)
        x, f, g = xn, fn, gn
    return x


def fit_bilinear_maxent(
    phi: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    o_w: np.ndarray,
    e_w: np.ndarray,
    psi: np.ndarray | None = None,
    *,
    l2_w: float = 10.0,
    l2_uv: float = 2.0,
    l2_psi: float = 5.0,
    maxiter: int = 120,
) -> dict[str, Any]:
    """Fit weighted logistic regression targeting within-doculect ``log(O_w / E_w)``."""
    f_dim = phi.shape[1]
    r_dim = 0 if psi is None else psi.shape[1]
    n_params = f_dim * f_dim + 2 * f_dim + 1 + r_dim
    x_mat = phi[xs]
    y_mat = phi[ys]
    tot = o_w + e_w
    scale = 1.0 / max(float(tot.sum()), 1.0)
    o_s = o_w * scale
    t_s = tot * scale
    lw = l2_w * scale
    luv = l2_uv * scale
    lpsi = l2_psi * scale

    def fun_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w_mat = theta[: f_dim * f_dim].reshape(f_dim, f_dim)
        u_vec = theta[f_dim * f_dim : f_dim * f_dim + f_dim]
        v_vec = theta[f_dim * f_dim + f_dim : f_dim * f_dim + 2 * f_dim]
        b_val = theta[f_dim * f_dim + 2 * f_dim]
        xw = x_mat @ w_mat
        s = np.einsum("ij,ij->i", xw, y_mat) + y_mat @ u_vec + x_mat @ v_vec + b_val
        if r_dim > 0 and psi is not None:
            w_psi = theta[f_dim * f_dim + 2 * f_dim + 1 :]
            s = s + psi @ w_psi
        sp = np.logaddexp(0.0, s)
        loss = float(np.sum(t_s * sp - o_s * s))
        loss += 0.5 * lw * float(np.sum(w_mat * w_mat))
        loss += 0.5 * luv * (float(np.sum(u_vec * u_vec)) + float(np.sum(v_vec * v_vec)))
        if r_dim > 0 and psi is not None:
            w_psi = theta[f_dim * f_dim + 2 * f_dim + 1 :]
            loss += 0.5 * lpsi * float(np.sum(w_psi * w_psi))

        sig = np.empty_like(s)
        pos = s >= 0.0
        sig[pos] = 1.0 / (1.0 + np.exp(-s[pos]))
        ez = np.exp(s[~pos])
        sig[~pos] = ez / (1.0 + ez)

        g_s = t_s * sig - o_s
        gw = (x_mat * g_s[:, None]).T @ y_mat + lw * w_mat
        gu = y_mat.T @ g_s + luv * u_vec
        gv = x_mat.T @ g_s + luv * v_vec
        gb = float(np.sum(g_s))
        grad = np.empty(n_params, dtype=np.float64)
        grad[: f_dim * f_dim] = gw.ravel()
        grad[f_dim * f_dim : f_dim * f_dim + f_dim] = gu
        grad[f_dim * f_dim + f_dim : f_dim * f_dim + 2 * f_dim] = gv
        grad[f_dim * f_dim + 2 * f_dim] = gb
        if r_dim > 0 and psi is not None:
            w_psi = theta[f_dim * f_dim + 2 * f_dim + 1 :]
            grad[f_dim * f_dim + 2 * f_dim + 1 :] = psi.T @ g_s + lpsi * w_psi
        return loss, grad

    theta0 = np.zeros(n_params, dtype=np.float64)
    theta = lbfgs_minimize(fun_grad, theta0, maxiter=maxiter, gtol=1e-6)
    return {
        "W": theta[: f_dim * f_dim].reshape(f_dim, f_dim),
        "u": theta[f_dim * f_dim : f_dim * f_dim + f_dim],
        "v": theta[f_dim * f_dim + f_dim : f_dim * f_dim + 2 * f_dim],
        "b": float(theta[f_dim * f_dim + 2 * f_dim]),
        "w_psi": theta[f_dim * f_dim + 2 * f_dim + 1 :] if r_dim > 0 else None,
    }


# ---------------------------------------------------------------------------
# Donor-Doculect Structural Envelope & Exact FFBS + Accept/Reject Sampler
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DonorEnvelope:
    """Real quantile-cleaned Lexibank donor-doculect structural envelope."""

    donor_id: str
    family_root: str
    n_words: int
    max_onset: int
    max_medial: int
    max_coda: int
    cv_template_probs: dict[str, float]
    licensed_onset_classes: tuple[str, ...]
    licensed_coda_classes: tuple[str, ...]
    ocp_place_weight: float
    vowel_harmony_weight: float
    heterorganic_nc_rate: float
    voicing_clash_rate: float
    onset_cc_rate: float
    coda_cc_rate: float

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> DonorEnvelope:
        return cls(
            donor_id=str(raw["donor_id"]),
            family_root=str(raw["family_root"]),
            n_words=int(raw.get("n_words", 200)),
            max_onset=int(raw["max_onset"]),
            max_medial=int(raw["max_medial"]),
            max_coda=int(raw["max_coda"]),
            cv_template_probs={str(k): float(v) for k, v in raw["cv_template_probs"].items()},
            licensed_onset_classes=tuple(str(x) for x in raw.get("licensed_onset_classes", ())),
            licensed_coda_classes=tuple(str(x) for x in raw.get("licensed_coda_classes", ())),
            ocp_place_weight=float(raw.get("ocp_place_weight", 0.5)),
            vowel_harmony_weight=float(raw.get("vowel_harmony_weight", 0.35)),
            heterorganic_nc_rate=float(raw.get("heterorganic_nc_rate", 0.25)),
            voicing_clash_rate=float(raw.get("voicing_clash_rate", 0.15)),
            onset_cc_rate=float(raw.get("onset_cc_rate", 0.05)),
            coda_cc_rate=float(raw.get("coda_cc_rate", 0.02)),
        )

    def to_grammar(self) -> SyllabificationGrammar:
        mgo = "medial_glide_only" in self.licensed_onset_classes
        allow_glide = (
            ("obstruent_glide" in self.licensed_onset_classes)
            or mgo
            or self.max_onset >= 2
        )
        allow_liq = ("obstruent_liquid" in self.licensed_onset_classes) and not mgo
        return SyllabificationGrammar(
            max_onset=max(1, min(3, self.max_onset)),
            max_coda=max(0, min(3, self.max_coda)),
            allow_medial_glide=allow_glide,
            allow_medial_liquid=allow_liq,
            medial_glide_only=mgo,
            licensed_onset_classes=self.licensed_onset_classes,
        )


def _donor_c_init_share(cv_template_probs: Mapping[str, float]) -> float:
    """Return total probability mass on C-initial CV skeletons in ``cv_template_probs``."""
    tot = sum(max(0.0, float(p)) for p in cv_template_probs.values())
    if tot <= 0.0:
        return 1.0
    c_mass = sum(
        max(0.0, float(p)) for sk, p in cv_template_probs.items() if sk.startswith("C")
    )
    return c_mass / tot


def select_donor_envelope(
    config: SimulationConfig,
    phonotactic_priors: Any | None,
    rng: np.random.Generator,
) -> DonorEnvelope | None:
    """Sample a Glottolog-stratified empirical donor structural envelope for ``config``.

    - Returns ``None`` for ``PresetName.GOLDEN_FIXTURE`` or if priors lack ``donor_envelopes``.
    - ``PresetName.OPEN`` samples freely across Glottolog root families (respecting any
      explicit ``initial_max_onset`` / ``initial_max_coda`` override when feasible).
    - Named scenario presets filter only by coarse structural envelope (no hand-tuned weights).
    """
    if config.preset is PresetName.GOLDEN_FIXTURE:
        return None
    if phonotactic_priors is None:
        return None
    raw_envelopes = getattr(phonotactic_priors, "donor_envelopes", None)
    if not raw_envelopes:
        return None

    all_envs = [DonorEnvelope.from_raw(item) for item in raw_envelopes]
    # Exclude citation-prefix-contaminated outlier donor envelopes whose C-initial share < 0.50
    # (e.g. Abkhaz a- 0.0%, Moskona 29%, Oneida 33%, Maasai 34%, Taushiro 34%).
    clean_envs = [e for e in all_envs if _donor_c_init_share(e.cv_template_probs) >= 0.50]
    if not clean_envs:
        clean_envs = all_envs
    preset = config.preset
    req_ons = config.phonology.initial_max_onset
    req_cod = config.phonology.initial_max_coda

    def _env_mean_vowels(env: DonorEnvelope) -> float:
        tot = sum(env.cv_template_probs.values())
        if tot <= 0.0:
            return 2.0
        return sum(sk.count("V") * p for sk, p in env.cv_template_probs.items()) / tot

    def _matches_preset(env: DonorEnvelope) -> bool:
        if preset is PresetName.TONAL_SINOSPHERE:
            coda_ok = any(
                c in env.licensed_coda_classes
                for c in ("nasal_or_voiceless_stop", "nasal_only", "sonorant_only")
            )
            return env.max_onset <= 2 and env.max_coda == 1 and coda_ok and _env_mean_vowels(env) <= 1.85
        if preset in (PresetName.ICELANDIC_ISOLATE, PresetName.FUSIONAL_PARADIGMATIC):
            return env.max_onset >= 2 and env.max_coda >= 1
        if preset in (PresetName.STANDARD, PresetName.HIGH_CONTACT_SPRACHBUND):
            return 1 <= env.max_onset <= 2 and 0 <= env.max_coda <= 2
        # PresetName.OPEN
        return True

    pool = [e for e in clean_envs if _matches_preset(e)]
    if not pool and preset is PresetName.TONAL_SINOSPHERE:
        pool = [
            e
            for e in clean_envs
            if e.max_onset <= 2
            and e.max_coda == 1
            and any(
                c in e.licensed_coda_classes
                for c in ("nasal_or_voiceless_stop", "nasal_only", "sonorant_only")
            )
        ]
    if not pool:
        pool = clean_envs

    # If explicit (initial_max_onset, initial_max_coda) were set (e.g. from open config or user override),
    # prefer matching envelopes while keeping a non-empty stratified pool.
    if req_ons is not None or req_cod is not None:
        exact = [
            e
            for e in pool
            if (req_ons is None or e.max_onset == req_ons)
            and (req_cod is None or e.max_coda == req_cod)
        ]
        if exact:
            pool = exact
        else:
            close = [
                e
                for e in pool
                if (req_ons is None or abs(e.max_onset - req_ons) <= 1)
                and (req_cod is None or abs(e.max_coda - req_cod) <= 1)
            ]
            if close:
                pool = close

    # Equal weight per Glottolog root family (stratified across families).
    fam_counts: dict[str, int] = {}
    for env in pool:
        fam_counts[env.family_root] = fam_counts.get(env.family_root, 0) + 1
    weights = np.array([1.0 / float(fam_counts[e.family_root]) for e in pool], dtype=np.float64)
    weights /= float(np.sum(weights))
    chosen = pool[int(rng.choice(len(pool), p=weights))]

    # Mild continuous jitter on non-local weights only (categorical licensing stays exact).
    ocp_j = float(np.clip(chosen.ocp_place_weight * math.exp(float(rng.normal(0.0, 0.12))), 0.0, 1.8))
    vh_j = float(np.clip(chosen.vowel_harmony_weight * math.exp(float(rng.normal(0.0, 0.12))), 0.0, 1.8))

    out_max_onset = chosen.max_onset
    out_max_medial = chosen.max_medial
    out_max_coda = chosen.max_coda
    out_onset_classes = chosen.licensed_onset_classes
    out_coda_classes = chosen.licensed_coda_classes
    out_cv_probs = chosen.cv_template_probs

    if preset is PresetName.TONAL_SINOSPHERE:
        # Sinosphere canon: max_coda==1 with {m,n,ŋ,p,t,k,ʔ,j,w} codas, CGV medial glides
        # (max_onset=2 restricted strictly to C+glide), and 1-2 syllable skeletons (len <= 5).
        out_max_onset = 2
        out_max_medial = 1
        out_max_coda = 1
        out_onset_classes = ("obstruent_glide", "medial_glide_only")
        out_coda_classes = ("sinosphere_coda", "nasal_or_voiceless_stop")
        sino_canon_probs: dict[str, float] = {}
        for sk, p in chosen.cv_template_probs.items():
            n_v = sk.count("V")
            if (
                1 <= n_v <= 2
                and len(sk) <= 5
                and "C" in sk
                and "VVV" not in sk
                and not sk.startswith("CCC")
                and not sk.endswith("CC")
            ):
                # Mildly favor monosyllabic CV/CVC/CGV/CGVC over longer 2-syllable roots.
                w_mult = 1.35 if n_v == 1 else 0.70
                sino_canon_probs[sk] = float(p) * w_mult
        # Ensure canonical Sinosphere CGV / CGVC / CV / CVC templates always have healthy support.
        canon_floor: dict[str, float] = {
            "CVC": 0.34,
            "CV": 0.24,
            "CCV": 0.13,
            "CCVC": 0.12,
            "CVCV": 0.10,
            "CVCVC": 0.07,
        }
        if not sino_canon_probs:
            sino_canon_probs = dict(canon_floor)
        else:
            tot_d = sum(sino_canon_probs.values())
            blended: dict[str, float] = {
                sk: 0.65 * (val / tot_d) for sk, val in sino_canon_probs.items()
            }
            for sk, fl in canon_floor.items():
                blended[sk] = blended.get(sk, 0.0) + 0.35 * fl
            sino_canon_probs = blended
        tot_s = sum(sino_canon_probs.values())
        out_cv_probs = {sk: round(val / tot_s, 6) for sk, val in sino_canon_probs.items()}

    return DonorEnvelope(
        donor_id=chosen.donor_id,
        family_root=chosen.family_root,
        n_words=chosen.n_words,
        max_onset=out_max_onset,
        max_medial=out_max_medial,
        max_coda=out_max_coda,
        cv_template_probs=out_cv_probs,
        licensed_onset_classes=out_onset_classes,
        licensed_coda_classes=out_coda_classes,
        ocp_place_weight=round(ocp_j, 4),
        vowel_harmony_weight=round(vh_j, 4),
        heterorganic_nc_rate=chosen.heterorganic_nc_rate,
        voicing_clash_rate=chosen.voicing_clash_rate,
        onset_cc_rate=chosen.onset_cc_rate,
        coda_cc_rate=chosen.coda_cc_rate,
    )


class PhonotacticSampler:
    """Exact 1D chain FFBS + exact accept/reject word sampler backed by ``Model C`` + donor envelope.

    Precompiles small active-inventory transition matrices (``|C| x |C|``, ``|C| x |V|``,
    ``|V| x |C|``, ``|V| x |V|``) once per family/inventory so per-word sampling runs in
    ~15-40 microseconds in pure NumPy.
    """

    def __init__(
        self,
        consonants: Sequence[str],
        vowels: Sequence[str],
        *,
        phonotactic_priors: Any | None = None,
        donor_envelope: DonorEnvelope | None = None,
        grammar: SyllabificationGrammar | None = None,
    ) -> None:
        self.consonants = tuple(dict.fromkeys(canonicalize_bipa_token(c) for c in consonants))
        self.vowels = tuple(dict.fromkeys(canonicalize_bipa_token(v) for v in vowels))
        self.n_c = len(self.consonants)
        self.n_v = len(self.vowels)
        self.donor = donor_envelope
        self.grammar = grammar if grammar is not None else (
            donor_envelope.to_grammar() if donor_envelope is not None else SyllabificationGrammar()
        )
        self.phonotactic_priors = phonotactic_priors

        self._syms = self.consonants + self.vowels
        self._c_idx = np.arange(self.n_c, dtype=np.int32)
        self._v_idx = np.arange(self.n_c, self.n_c + self.n_v, dtype=np.int32)
        self._phi = build_phi_matrix(self._syms)
        self._props = compute_symbol_props(self._syms)

        model_blob = (
            getattr(phonotactic_priors, "phonotactic_model", None)
            if phonotactic_priors is not None
            else None
        )
        self._s_min = float(model_blob.get("s_min", -4.0)) if isinstance(model_blob, Mapping) else -4.0
        self._s_max = float(model_blob.get("s_max", 2.8)) if isinstance(model_blob, Mapping) else 2.8

        # 1. Positional unigram marginals (with coda licensing mask & onset/coda cluster slot marginals).
        self._strict_sinosphere_coda = bool(
            self.donor is not None and "sinosphere_coda" in self.donor.licensed_coda_classes
        )
        self._medial_glide_only = bool(
            self.donor is not None and "medial_glide_only" in self.donor.licensed_onset_classes
        )
        self._sinosphere_coda_set: frozenset[str] = frozenset(
            c for c in self.consonants if c in SINOSPHERE_ALLOWED_CODAS
        )
        self._u_init_c = self._build_unigram(self.consonants, is_vowel=False, pos_key="initial")
        self._u_med_c = self._build_unigram(self.consonants, is_vowel=False, pos_key="medial")
        self._u_final_c = self._build_unigram(self.consonants, is_vowel=False, pos_key="final", coda_mask=True)
        self._u_onset_c1 = self._build_slot_marginal(self.consonants, "onset_c1", fallback=self._u_init_c)
        self._u_onset_c2 = self._build_slot_marginal(self.consonants, "onset_c2", fallback=self._u_med_c)
        if self._medial_glide_only:
            glide_mask = np.array(
                [1.0 if sym in DEFAULT_MEDIAL_GLIDES else 0.0 for sym in self.consonants],
                dtype=np.float64,
            )
            if float(np.sum(glide_mask)) > 0.0:
                g_u = self._u_onset_c2 * glide_mask
                g_sum = float(np.sum(g_u))
                self._u_onset_c2 = (g_u / g_sum) if g_sum > 0.0 else (glide_mask / float(np.sum(glide_mask)))
        self._u_coda_c1 = self._build_slot_marginal(self.consonants, "coda_c1", fallback=self._u_final_c, coda_mask=True)
        self._u_coda_c2 = self._build_slot_marginal(self.consonants, "coda_c2", fallback=self._u_final_c, coda_mask=True)

        self._u_init_v = self._build_unigram(self.vowels, is_vowel=True, pos_key="initial")
        self._u_med_v = self._build_unigram(self.vowels, is_vowel=True, pos_key="medial")
        self._u_final_v = self._build_unigram(self.vowels, is_vowel=True, pos_key="final")

        # 2. Pairwise Model C log-potentials and exponentiated chain potentials.
        self._log_pot: dict[str, np.ndarray] = {}
        self._psi_mat: dict[str, np.ndarray] = {}
        self._compile_pairwise_potentials(model_blob if isinstance(model_blob, Mapping) else None)

        # 3. Non-local weights (C1VC2 OCP-Place, V1...V2 harmony, position-split CCC contour).
        nl = model_blob.get("nonlocal_weights", {}) if isinstance(model_blob, Mapping) else {}
        self._ocp_same_place = float(nl.get("c1vc2_same_place_nonid", -0.35))
        self._ocp_identical = float(nl.get("c1vc2_identical", -0.10))
        self._vh_same_back = float(nl.get("v1v2_same_back", 0.25))
        self._vh_same_round = float(nl.get("v1v2_same_round", 0.15))
        self._vh_identical = float(nl.get("v1v2_identical", 0.25))

        raw_ccc = model_blob.get("ccc_shape_weights", {}) if isinstance(model_blob, Mapping) else {}
        self._ccc_w: dict[str, np.ndarray] = {}
        for pos_name in ("onset", "medial", "coda"):
            sub = raw_ccc.get(pos_name, {})
            if isinstance(sub, Mapping) and sub:
                self._ccc_w[pos_name] = np.array(
                    [float(sub.get(nm, 0.0)) for nm in CCC_FEAT_NAMES], dtype=np.float64
                )
            else:
                # Sensible typological fallback if model_blob absent
                if pos_name == "medial":
                    self._ccc_w[pos_name] = np.array([1.2, 0.1, -0.8, -0.6, -1.0, -0.8], dtype=np.float64)
                else:
                    self._ccc_w[pos_name] = np.array([1.4, -1.8, -1.2, -1.2, -1.4, -1.2], dtype=np.float64)

        self._fmax_cache: dict[str, float] = {}
        self._slot_template_cache: dict[str, list[SegSlot]] = {}

    def _build_unigram(
        self,
        segs: Sequence[str],
        *,
        is_vowel: bool,
        pos_key: str,
        coda_mask: bool = False,
    ) -> np.ndarray:
        n = len(segs)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        priors = self.phonotactic_priors
        pos_w = getattr(priors, "positional_bipa_weights", None) if priors is not None else None
        if not pos_w:
            arr = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            pmap = pos_w.get(pos_key, {})
            cmap = pos_w.get("vowels" if is_vowel else "consonants", {})
            arr = np.empty(n, dtype=np.float64)
            floor = 0.0025
            for i, sym in enumerate(segs):
                wp = float(pmap.get(sym, 0.0))
                wc = float(cmap.get(sym, 0.0))
                if wp > 0.0 and wc > 0.0:
                    arr[i] = 0.65 * wp + 0.35 * wc
                elif wc > 0.0:
                    arr[i] = 0.50 * wc + floor
                elif wp > 0.0:
                    arr[i] = 0.50 * wp + floor
                else:
                    arr[i] = floor
        if coda_mask and not is_vowel and self.donor is not None and self.donor.licensed_coda_classes:
            unlicensed_floor = 0.0 if self._strict_sinosphere_coda else 0.015
            licensed = np.array(
                [
                    1.0
                    if is_coda_consonant_licensed(
                        i, self.donor.licensed_coda_classes, self._props, sym_list=self.consonants
                    )
                    else unlicensed_floor
                    for i in range(n)
                ],
                dtype=np.float64,
            )
            if float(np.sum(arr * licensed)) > 0.0 and np.any(licensed > 0.5):
                arr = arr * licensed
        tot = float(np.sum(arr))
        return (arr / tot) if tot > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    def _build_slot_marginal(
        self,
        segs: Sequence[str],
        key: str,
        *,
        fallback: np.ndarray,
        coda_mask: bool = False,
    ) -> np.ndarray:
        priors = self.phonotactic_priors
        model_blob = getattr(priors, "phonotactic_model", None) if priors is not None else None
        slot_m = model_blob.get("slot_marginals", {}) if isinstance(model_blob, Mapping) else {}
        smap = slot_m.get(key)
        if not isinstance(smap, Mapping) or not smap:
            return fallback.copy()
        n = len(segs)
        arr = np.empty(n, dtype=np.float64)
        floor = 0.0015
        for i, sym in enumerate(segs):
            w = float(smap.get(sym, 0.0))
            arr[i] = (0.80 * w + 0.20 * float(fallback[i])) if w > 0.0 else (0.15 * float(fallback[i]) + floor)
        if coda_mask and self.donor is not None and self.donor.licensed_coda_classes:
            unlicensed_floor = 0.0 if self._strict_sinosphere_coda else 0.015
            licensed = np.array(
                [
                    1.0
                    if is_coda_consonant_licensed(
                        i, self.donor.licensed_coda_classes, self._props, sym_list=self.consonants
                    )
                    else unlicensed_floor
                    for i in range(n)
                ],
                dtype=np.float64,
            )
            if np.any(licensed > 0.5):
                arr = arr * licensed
        tot = float(np.sum(arr))
        return (arr / tot) if tot > 0.0 else fallback.copy()

    def _compile_pairwise_potentials(self, model_blob: Mapping[str, Any] | None) -> None:
        contexts_blob = model_blob.get("contexts", {}) if model_blob is not None else {}

        for ctx in PHONOTACTIC_CONTEXTS:
            if ctx in ("onset_CC", "medial_CC", "coda_CC"):
                row_idx, col_idx = self._c_idx, self._c_idx
                row_syms, col_syms = self.consonants, self.consonants
            elif ctx == "CV":
                row_idx, col_idx = self._c_idx, self._v_idx
                row_syms, col_syms = self.consonants, self.vowels
            elif ctx == "VC":
                row_idx, col_idx = self._v_idx, self._c_idx
                row_syms, col_syms = self.vowels, self.consonants
            else:
                row_idx, col_idx = self._v_idx, self._v_idx
                row_syms, col_syms = self.vowels, self.vowels

            nr, nc = len(row_idx), len(col_idx)
            s_mat = np.zeros((nr, nc), dtype=np.float64)

            c_data = contexts_blob.get(ctx) if isinstance(contexts_blob, Mapping) else None
            if isinstance(c_data, Mapping) and "W" in c_data:
                w_mat = np.asarray(c_data["W"], dtype=np.float64)
                u_vec = np.asarray(c_data["u"], dtype=np.float64)
                v_vec = np.asarray(c_data["v"], dtype=np.float64)
                b_val = float(c_data["b"])
                phi_r = self._phi[row_idx]
                phi_c = self._phi[col_idx]
                s_mat = (phi_r @ w_mat) @ phi_c.T + (phi_r @ v_vec)[:, None] + (phi_c @ u_vec)[None, :] + b_val

                w_psi_raw = c_data.get("w_psi")
                if w_psi_raw is not None:
                    w_psi = np.asarray(w_psi_raw, dtype=np.float64)
                    expected_len = len(rel_names_for_ctx(ctx))
                    if len(w_psi) == expected_len:
                        for i_r, gi in enumerate(row_idx.tolist()):
                            for j_c, gj in enumerate(col_idx.tolist()):
                                s_mat[i_r, j_c] += float(np.dot(compute_psi_pair(ctx, gi, gj, self._props), w_psi))

                overrides = c_data.get("pair_overrides")
                if isinstance(overrides, Mapping):
                    for i_r, sr in enumerate(row_syms):
                        for j_c, sc in enumerate(col_syms):
                            dv = overrides.get(f"{sr}\t{sc}")
                            if dv is not None:
                                s_mat[i_r, j_c] += float(dv)

            # Apply donor structural licensing masks on CC & VV matrices.
            hard_zero_mask = np.zeros((nr, nc), dtype=bool)
            if ctx == "VV":
                # Ban identical root hiatus (V_i V_i) AND same-base-quality bimodal V_iː V_i / V_i V_iː
                # hiatus (Iter-7 SP3: e.g. oː o) inside a single root morph whenever >= 2 distinct base
                # vowel qualities exist.
                if nr > 1 and nc > 1:
                    n_base_col_v = len({sc.replace("ː", "") for sc in col_syms})
                    for i_r, sr in enumerate(row_syms):
                        sr_base = sr.replace("ː", "")
                        for j_c, sc in enumerate(col_syms):
                            if sr == sc or (n_base_col_v >= 2 and sr_base == sc.replace("ː", "")):
                                hard_zero_mask[i_r, j_c] = True
            elif ctx in ("onset_CC", "medial_CC", "coda_CC"):
                has_glides = any(s in DEFAULT_MEDIAL_GLIDES for s in col_syms)
                for i_r, sr in enumerate(row_syms):
                    for j_c, sc in enumerate(col_syms):
                        if sr == sc:
                            hard_zero_mask[i_r, j_c] = True
                            continue
                        if sr in LARYNGEAL_SYMBOLS and sc in LARYNGEAL_SYMBOLS:
                            hard_zero_mask[i_r, j_c] = True
                            continue
                        if ctx == "onset_CC" and sr in LARYNGEAL_SYMBOLS and get_feature_vector(sc)["consonantal"] == "+":
                            hard_zero_mask[i_r, j_c] = True
                            continue
                        if self.donor is not None:
                            if ctx == "onset_CC" and self._medial_glide_only and has_glides:
                                # Strict CGV medial glide licensing (pj, kw, lj, ...; no pr/pl/st/pt).
                                if sc not in DEFAULT_MEDIAL_GLIDES or sr in DEFAULT_MEDIAL_GLIDES or sr in LARYNGEAL_SYMBOLS:
                                    hard_zero_mask[i_r, j_c] = True
                                    continue
                            if ctx == "onset_CC" and self.donor.licensed_onset_classes:
                                cls = classify_onset_cc(int(row_idx[i_r]), int(col_idx[j_c]), self._props)
                                if cls not in self.donor.licensed_onset_classes:
                                    s_mat[i_r, j_c] = min(s_mat[i_r, j_c] - 2.5, self._s_min)
                            elif ctx == "coda_CC" and self.donor.licensed_coda_classes:
                                cls = classify_coda_cc(int(row_idx[i_r]), int(col_idx[j_c]), self._props)
                                if cls == "other_coda_cc" or cls not in self.donor.licensed_coda_classes:
                                    s_mat[i_r, j_c] = min(s_mat[i_r, j_c] - 2.5, self._s_min)

            s_clipped = np.clip(s_mat, self._s_min, self._s_max)
            psi_mat = np.exp(s_clipped)
            if np.any(hard_zero_mask):
                # Keep fallback alive if an entire 1-consonant inventory would zero out
                if nr > 1 and nc > 1:
                    psi_mat[hard_zero_mask] = 0.0
                    # Ensure every row still has > 0 mass
                    row_sums = psi_mat.sum(axis=1)
                    zero_rows = row_sums <= 0.0
                    if np.any(zero_rows):
                        psi_mat[zero_rows] = math.exp(self._s_min)
            self._log_pot[ctx] = s_clipped
            self._psi_mat[ctx] = psi_mat

    def pair_log_potential(self, ctx: str, sym_a: str, sym_b: str) -> float:
        """Return Model C clipped log-potential for ``(sym_a, sym_b)`` in ``ctx``."""
        a = canonicalize_bipa_token(sym_a)
        b = canonicalize_bipa_token(sym_b)
        if ctx in ("onset_CC", "medial_CC", "coda_CC"):
            ia = self.consonants.index(a)
            ib = self.consonants.index(b)
        elif ctx == "CV":
            ia = self.consonants.index(a)
            ib = self.vowels.index(b)
        elif ctx == "VC":
            ia = self.vowels.index(a)
            ib = self.consonants.index(b)
        else:
            ia = self.vowels.index(a)
            ib = self.vowels.index(b)
        return float(self._log_pot[ctx][ia, ib])

    def score_word_joint_logprob(self, segments: Sequence[str]) -> float:
        """Return unnormalized log-probability under (positional unigrams + Model C + nonlocal)."""
        L = len(segments)
        if L == 0:
            return 0.0
        c_map = {s: i for i, s in enumerate(self.consonants)}
        v_map = {s: i for i, s in enumerate(self.vowels)}
        skel_chars: list[str] = []
        local_ids: list[int] = []
        global_ids: list[int] = []
        for raw in segments:
            s = canonicalize_bipa_token(raw)
            if s in c_map:
                skel_chars.append("C")
                idx = c_map[s]
                local_ids.append(idx)
                global_ids.append(idx)
            elif s in v_map:
                skel_chars.append("V")
                idx = v_map[s]
                local_ids.append(idx)
                global_ids.append(self.n_c + idx)
            else:
                return -1e9
        skel = "".join(skel_chars)
        first_v = skel.find("V")
        last_v = skel.rfind("V")
        tot = 0.0
        for t in range(L):
            u_vec = self._unary_for_pos(skel, t, first_v, last_v)
            p_u = float(u_vec[local_ids[t]])
            tot += math.log(max(p_u, 1e-12))
        for t in range(L - 1):
            ctx = self._edge_context(skel, t, first_v, last_v)
            p_edge = float(self._psi_mat[ctx][local_ids[t], local_ids[t + 1]])
            tot += math.log(max(p_edge, 1e-12))
        tot += self._nonlocal_score(skel, global_ids, first_v, last_v)
        return tot

    @staticmethod
    def _cap_consonantless_mass(
        eligible: list[tuple[str, float]],
        *,
        max_cless_share: float = 0.02,
    ) -> list[tuple[str, float]]:
        """Ban VVV+ skeletons and cap consonantless (0-C, e.g. VV) root mass at <= 2%."""
        cleaned = [(sk, max(1e-8, float(p))) for sk, p in eligible if "VVV" not in sk]
        if not cleaned:
            return []
        has_c = [(sk, p) for sk, p in cleaned if "C" in sk]
        no_c = [(sk, p) for sk, p in cleaned if "C" not in sk and len(sk) <= 2]
        if not has_c:
            return cleaned
        if not no_c:
            return has_c
        tot_c = sum(p for _, p in has_c)
        tot_nc = sum(p for _, p in no_c)
        tot = tot_c + tot_nc
        if tot <= 0.0:
            return has_c
        nc_share = tot_nc / tot
        if nc_share <= max_cless_share:
            return has_c + no_c
        scale_nc = (max_cless_share / nc_share) * (tot_c / max(1e-12, (1.0 - max_cless_share) * tot))
        return has_c + [(sk, p * scale_nc) for sk, p in no_c]

    @staticmethod
    def _clip_c_init_mass(
        eligible: list[tuple[str, float]],
        *,
        min_c_init: float = 0.60,
        max_c_init: float = 0.95,
        max_cless_share: float = 0.02,
    ) -> list[tuple[str, float]]:
        """Smoothly reweight C-initial vs V-initial skeleton mass into ``[min_c_init, max_c_init]``.

        Applies only when both C-initial and V-initial licit skeletons exist, and never inflates
        consonantless (0-C, e.g. ``VV``) templates above ``max_cless_share``.
        """
        if not eligible:
            return []
        c_items = [(sk, max(1e-8, float(p))) for sk, p in eligible if sk.startswith("C")]
        v_items = [(sk, max(1e-8, float(p))) for sk, p in eligible if sk.startswith("V")]
        if not c_items or not v_items:
            return eligible
        tot_c = sum(p for _, p in c_items)
        tot_v = sum(p for _, p in v_items)
        tot = tot_c + tot_v
        if tot <= 0.0:
            return eligible
        cur_c = tot_c / tot
        if min_c_init <= cur_c <= max_c_init:
            return eligible
        if cur_c < min_c_init:
            target_c = min_c_init
            target_v = 1.0 - target_c
            scale_c = (target_c * tot) / max(1e-12, tot_c)
            scale_v = (target_v * tot) / max(1e-12, tot_v)
            return [(sk, p * scale_c) for sk, p in c_items] + [(sk, p * scale_v) for sk, p in v_items]
        # cur_c > max_c_init: lift V-initial mass to (1 - max_c_init) using C-containing V-initial templates
        # so consonantless (0-C) skeletons stay strictly capped <= max_cless_share.
        v_with_c = [(sk, p) for sk, p in v_items if "C" in sk]
        v_no_c = [(sk, p) for sk, p in v_items if "C" not in sk]
        if not v_with_c:
            return eligible
        target_c = max_c_init
        target_v_total = 1.0 - target_c
        cless_target = min(sum(p for _, p in v_no_c) / tot, max_cless_share, target_v_total * 0.4)
        v_with_c_target = max(1e-8, target_v_total - cless_target)
        scale_c = (target_c * tot) / max(1e-12, tot_c)
        tot_vwc = sum(p for _, p in v_with_c)
        scale_vwc = (v_with_c_target * tot) / max(1e-12, tot_vwc)
        out = [(sk, p * scale_c) for sk, p in c_items] + [(sk, p * scale_vwc) for sk, p in v_with_c]
        if v_no_c:
            tot_vnc = sum(p for _, p in v_no_c)
            scale_vnc = (cless_target * tot) / max(1e-12, tot_vnc)
            out.extend((sk, p * scale_vnc) for sk, p in v_no_c)
        return out

    def sample_skeleton(
        self,
        rng: np.random.Generator,
        *,
        min_length: int = 2,
        max_length: int = 8,
        grammar: SyllabificationGrammar | None = None,
    ) -> str:
        """Sample a licit CV skeleton from the donor envelope's template distribution."""
        gram = grammar if grammar is not None else self.grammar
        eff_max_len = min(max_length, 5) if self._strict_sinosphere_coda else max_length
        has_glides = any(s in DEFAULT_MEDIAL_GLIDES for s in self.consonants)

        def _sino_onset_ok(sk: str) -> bool:
            if self._medial_glide_only and not has_glides and sk.startswith("CC"):
                return False
            return True

        if self.donor is not None and self.donor.cv_template_probs:
            eligible = [
                (sk, p)
                for sk, p in self.donor.cv_template_probs.items()
                if "V" in sk
                and "VVV" not in sk
                and min_length <= len(sk) <= eff_max_len
                and is_skeleton_licit_for_grammar(sk, gram)
                and _sino_onset_ok(sk)
            ]
            if not eligible:
                eligible = [
                    (sk, p)
                    for sk, p in self.donor.cv_template_probs.items()
                    if "V" in sk
                    and "VVV" not in sk
                    and is_skeleton_licit_for_grammar(sk, gram)
                    and _sino_onset_ok(sk)
                ]
            eligible = self._cap_consonantless_mass(eligible, max_cless_share=0.02)
            if eligible:
                # If this donor empirically allows coda CC clusters (max_coda >= 2, coda_cc_rate >= 0.02)
                # but top-K template truncation omitted individual ...CC skeletons, restore donor-empirical
                # CVCC / CVCVCC mass proportional to the donor's own coda_cc_rate.
                if (
                    gram.max_coda >= 2
                    and self.donor.max_coda >= 2
                    and self.donor.coda_cc_rate >= 0.02
                    and not any(sk.endswith("CC") for sk, _ in eligible)
                ):
                    cc_mass = min(0.25, float(self.donor.coda_cc_rate))
                    extra_cc: list[tuple[str, float]] = []
                    for cand_cc, share in (("CVCC", 0.60), ("CVCVCC", 0.40)):
                        if min_length <= len(cand_cc) <= eff_max_len and is_skeleton_licit_for_grammar(
                            cand_cc, gram
                        ):
                            extra_cc.append((cand_cc, cc_mass * share))
                    if extra_cc:
                        base_sum = sum(max(1e-8, p) for _, p in eligible)
                        scale = max(1e-6, 1.0 - sum(p for _, p in extra_cc)) / max(1e-8, base_sum)
                        eligible = [(sk, max(1e-8, p) * scale) for sk, p in eligible] + extra_cc
                eligible = self._clip_c_init_mass(eligible, min_c_init=0.60, max_c_init=0.95)
                probs = np.array([max(1e-8, p) for _, p in eligible], dtype=np.float64)
                probs /= float(np.sum(probs))
                return eligible[int(rng.choice(len(eligible), p=probs))][0]

        if self.phonotactic_priors is not None and getattr(self.phonotactic_priors, "morpheme_cv_templates", ()):
            eligible_t = [
                (t.skeleton, float(t.prob))
                for t in self.phonotactic_priors.morpheme_cv_templates
                if "V" in t.skeleton
                and "VVV" not in t.skeleton
                and min_length <= len(t.skeleton) <= eff_max_len
                and is_skeleton_licit_for_grammar(t.skeleton, gram)
                and _sino_onset_ok(t.skeleton)
            ]
            eligible_t = self._cap_consonantless_mass(eligible_t, max_cless_share=0.02)
            eligible_t = self._clip_c_init_mass(eligible_t, min_c_init=0.60, max_c_init=0.95)
            if eligible_t:
                probs = np.array([p for _, p in eligible_t], dtype=np.float64)
                probs /= float(np.sum(probs))
                return eligible_t[int(rng.choice(len(eligible_t), p=probs))][0]

        fallback = ("CV", "CVCV", "CVC", "VCV")
        ok = [s for s in fallback if min_length <= len(s) <= eff_max_len and is_skeleton_licit_for_grammar(s, gram)]
        if not ok:
            ok = ["CV"] if eff_max_len < 4 else ["CV", "CVCV"]
        return ok[int(rng.integers(0, len(ok)))]

    def _unary_for_pos(self, skel: str, t: int, first_v: int, last_v: int) -> np.ndarray:
        L = len(skel)
        if skel[t] == "V":
            if t == 0:
                return self._u_init_v
            if t == L - 1:
                return self._u_final_v
            return self._u_med_v
        # Consonant slot
        if first_v >= 2 and t < first_v:
            return self._u_onset_c1 if t == 0 else self._u_onset_c2
        if last_v != -1 and t > last_v:
            coda_len = L - 1 - last_v
            if coda_len >= 2:
                return self._u_coda_c1 if t == last_v + 1 else self._u_coda_c2
            return self._u_final_c
        if t == 0:
            return self._u_init_c
        if t == L - 1:
            return self._u_final_c
        if self._strict_sinosphere_coda and t + 1 < L and skel[t + 1] == "C":
            return self._u_final_c
        return self._u_med_c

    @staticmethod
    def _edge_context(skel: str, t: int, first_v: int, last_v: int) -> str:
        a, b = skel[t], skel[t + 1]
        if a == "C" and b == "C":
            if first_v == -1 or t + 1 < first_v:
                return "onset_CC"
            if last_v != -1 and t > last_v:
                return "coda_CC"
            return "medial_CC"
        if a == "C" and b == "V":
            return "CV"
        if a == "V" and b == "C":
            return "VC"
        return "VV"

    def _nonlocal_fmax(self, skel: str, first_v: int, last_v: int) -> float:
        cached = self._fmax_cache.get(skel)
        if cached is not None:
            return cached
        L = len(skel)
        ocp_w = self.donor.ocp_place_weight if self.donor is not None else 0.5
        vh_w = self.donor.vowel_harmony_weight if self.donor is not None else 0.35

        fmax = 0.0
        # 1. C1 V C2 upper bound
        if ocp_w > 0.0:
            for k in range(L - 2):
                if skel[k] == "C" and skel[k + 1] == "V" and skel[k + 2] == "C":
                    fmax += ocp_w * max(0.0, self._ocp_same_place, self._ocp_identical)

        # 2. V1 C+ V2 upper bound
        if vh_w > 0.0:
            prev_v = -1
            for k in range(L):
                if skel[k] == "V":
                    if prev_v != -1 and k - prev_v >= 2:
                        fmax += vh_w * (
                            max(0.0, self._vh_same_back)
                            + max(0.0, self._vh_same_round)
                            + max(0.0, self._vh_identical)
                        )
                    prev_v = k

        # 3. CCC triple upper bound per consonant run >= 3
        k = 0
        while k < L:
            if skel[k] == "C":
                j = k
                while j < L and skel[j] == "C":
                    j += 1
                rl = j - k
                if rl >= 3:
                    pos = "onset" if (first_v == -1 or j <= first_v) else ("coda" if k > last_v else "medial")
                    w_vec = self._ccc_w[pos]
                    # Upper bound over all binary 0/1 feature vectors: sum of positive weights.
                    pos_sum = float(np.sum(np.maximum(w_vec, 0.0)))
                    fmax += (rl - 2) * pos_sum
                k = j
            else:
                k += 1

        self._fmax_cache[skel] = fmax
        return fmax

    def _nonlocal_score(
        self,
        skel: str,
        global_ids: Sequence[int],
        first_v: int,
        last_v: int,
    ) -> float:
        L = len(skel)
        ocp_w = self.donor.ocp_place_weight if self.donor is not None else 0.5
        vh_w = self.donor.vowel_harmony_weight if self.donor is not None else 0.35
        pl = self._props["place"]
        bk = self._props["back"]
        rd = self._props["rnd"]

        score = 0.0
        # 1. C1 V C2 OCP-Place
        if ocp_w > 0.0:
            for k in range(L - 2):
                if skel[k] == "C" and skel[k + 1] == "V" and skel[k + 2] == "C":
                    x, y = global_ids[k], global_ids[k + 2]
                    if x == y:
                        score += ocp_w * self._ocp_identical
                    elif pl[x] in ("LAB", "COR", "DOR") and pl[x] == pl[y]:
                        score += ocp_w * self._ocp_same_place

        # 2. V1 C+ V2 vowel harmony
        if vh_w > 0.0:
            prev_v_idx = -1
            prev_v_gid = -1
            for k in range(L):
                if skel[k] == "V":
                    gid = global_ids[k]
                    if prev_v_idx != -1 and k - prev_v_idx >= 2:
                        if gid == prev_v_gid:
                            score += vh_w * self._vh_identical
                        if bk[prev_v_gid] != 0 and bk[prev_v_gid] == bk[gid]:
                            score += vh_w * self._vh_same_back
                        if rd[prev_v_gid] == rd[gid]:
                            score += vh_w * self._vh_same_round
                    prev_v_idx = k
                    prev_v_gid = gid

        # 3. Position-specific CCC contour
        k = 0
        while k < L:
            if skel[k] == "C":
                j = k
                while j < L and skel[j] == "C":
                    j += 1
                rl = j - k
                if rl >= 3:
                    pos = "onset" if (first_v == -1 or j <= first_v) else ("coda" if k > last_v else "medial")
                    w_vec = self._ccc_w[pos]
                    for m in range(k, j - 2):
                        score += float(np.dot(compute_ccc_features(global_ids[m : m + 3], self._props), w_vec))
                k = j
            else:
                k += 1

        return score

    def _ffbs_draw(
        self,
        skel: str,
        rng: np.random.Generator,
        *,
        allow_initial_geminates: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Draw ``(local_ids, global_ids)`` from exact 1D chain distribution via FFBS."""
        L = len(skel)
        first_v = skel.find("V")
        last_v = skel.rfind("V")

        unaries = [self._unary_for_pos(skel, t, first_v, last_v) for t in range(L)]
        if not allow_initial_geminates and L > 0 and skel[0] == "C":
            u0 = unaries[0].copy()
            for ci, c_sym in enumerate(self.consonants):
                if (BIPA_INVENTORY.get(c_sym) or get_feature_vector(c_sym))["long"] == "+":
                    u0[ci] = 0.0
            s0 = float(u0.sum())
            if s0 > 0.0:
                unaries[0] = u0 / s0
        edges = [self._psi_mat[self._edge_context(skel, t, first_v, last_v)] for t in range(L - 1)]

        # Backward pass
        betas: list[np.ndarray] = [unaries[-1]] * L
        b_cur = unaries[-1].copy()
        s = float(b_cur.sum())
        if s > 0.0:
            b_cur /= s
        betas[L - 1] = b_cur

        for t in range(L - 2, -1, -1):
            msg = edges[t] @ betas[t + 1]
            b_t = unaries[t] * msg
            s_t = float(b_t.sum())
            if s_t > 0.0:
                b_t /= s_t
            else:
                b_t = unaries[t].copy()
            betas[t] = b_t

        # Forward pass
        local_ids: list[int] = [0] * L
        global_ids: list[int] = [0] * L

        p0 = betas[0]
        x0 = int(rng.choice(len(p0), p=p0))
        local_ids[0] = x0
        global_ids[0] = x0 if skel[0] == "C" else (self.n_c + x0)

        for t in range(1, L):
            w_t = edges[t - 1][local_ids[t - 1]] * betas[t]
            s_w = float(w_t.sum())
            if s_w > 0.0:
                p_t = w_t / s_w
            else:
                p_t = unaries[t]
            xt = int(rng.choice(len(p_t), p=p_t))
            local_ids[t] = xt
            global_ids[t] = xt if skel[t] == "C" else (self.n_c + xt)

        return local_ids, global_ids

    def _has_grammar_or_hard_violation(
        self,
        segs: Sequence[str],
        grammar: SyllabificationGrammar,
    ) -> bool:
        n = len(segs)
        v_run = 0
        for i in range(n):
            is_v = (BIPA_INVENTORY.get(segs[i]) or get_feature_vector(segs[i]))["syllabic"] == "+"
            if is_v:
                v_run += 1
                if v_run >= 3:
                    return True
            else:
                v_run = 0
            if i + 1 < n:
                a, b = segs[i], segs[i + 1]
                if a == b:
                    # Ban adjacent identical consonants AND identical root hiatus V_i V_i (when >= 2 vowels).
                    if not is_v or self.n_v >= 2:
                        return True
                elif (
                    is_v
                    and (BIPA_INVENTORY.get(b) or get_feature_vector(b))["syllabic"] == "+"
                    and a.replace("ː", "") == b.replace("ː", "")
                    and len({v.replace("ː", "") for v in self.vowels}) >= 2
                ):
                    # Iter-7 SP3: Ban monomorphemic same-base-quality V_iː V_i / V_i V_iː hiatus (e.g. oː o).
                    return True
                if a in LARYNGEAL_SYMBOLS and b in LARYNGEAL_SYMBOLS:
                    return True
        tmp_slots = [
            SegSlot.model_construct(slot_id=f"s{i}", symbol=sym, morph_id="m0")
            for i, sym in enumerate(segs)
        ]
        if find_phonotactic_violations(tmp_slots, (), grammar):
            return True
        if (self._strict_sinosphere_coda and self._sinosphere_coda_set) or self._medial_glide_only:
            tmp_form = WordForm.model_construct(
                form_id="F_CHK",
                variety_id="N00",
                concept_id="C0",
                slots=tuple(tmp_slots),
                boundaries=(),
                morphs=(),
                tones=(),
                syllables=(),
                etymon_id="E0",
            )
            syl_form = syllabify_word(tmp_form, grammar=grammar, stress_system="none")
            slot_by_id = {s.slot_id: s.symbol for s in syl_form.slots}
            for syl in syl_form.syllables:
                if self._strict_sinosphere_coda and self._sinosphere_coda_set:
                    for cid in syl.coda_slot_ids:
                        if slot_by_id[cid] not in self._sinosphere_coda_set:
                            return True
                if self._medial_glide_only:
                    pre = syl.onset_slot_ids + syl.medial_slot_ids
                    if len(pre) >= 2:
                        if len(pre) > 2 or slot_by_id[pre[1]] not in DEFAULT_MEDIAL_GLIDES:
                            return True
        return False

    def sample_segments(
        self,
        skeleton: str,
        rng: np.random.Generator,
        *,
        grammar: SyllabificationGrammar | None = None,
        max_attempts: int = 48,
    ) -> tuple[str, ...]:
        """Draw segments for ``skeleton`` via exact FFBS + exact accept/reject.

        Guarantees ``find_phonotactic_violations == ()`` when ``skeleton`` is licit for
        ``grammar`` (and falls back cleanly to a guaranteed-licit ``CV`` / ``CVCV`` draw
        if bounded retries are exhausted on a constrained inventory).
        """
        gram = grammar if grammar is not None else self.grammar
        skel = skeleton
        first_v = skel.find("V")
        last_v = skel.rfind("V")
        fmax = self._nonlocal_fmax(skel, first_v, last_v)

        check_gram = "V" in skel and is_skeleton_licit_for_grammar(skel, gram)
        best_valid: tuple[str, ...] | None = None
        best_valid_score = -1e18

        for _ in range(max_attempts):
            local_ids, global_ids = self._ffbs_draw(
                skel, rng, allow_initial_geminates=gram.allow_initial_geminates
            )
            segs = tuple(
                self.consonants[lid] if ch == "C" else self.vowels[lid]
                for ch, lid in zip(skel, local_ids, strict=True)
            )
            if (
                not gram.allow_initial_geminates
                and segs
                and (BIPA_INVENTORY.get(segs[0]) or get_feature_vector(segs[0]))["syllabic"] == "-"
                and (BIPA_INVENTORY.get(segs[0]) or get_feature_vector(segs[0]))["long"] == "+"
            ):
                continue
            if check_gram and self._has_grammar_or_hard_violation(segs, gram):
                continue

            f_nl = self._nonlocal_score(skel, global_ids, first_v, last_v)
            if f_nl > best_valid_score:
                best_valid_score = f_nl
                best_valid = segs

            log_acc = min(0.0, f_nl - fmax)
            if log_acc >= 0.0 or math.log(max(float(rng.random()), 1e-15)) < log_acc:
                return segs

        if best_valid is not None:
            return best_valid

        # Guaranteed-licit fallback on CV / CVCV (no consonant clusters -> 0 grammar violations).
        fallback_skel = "CV" if len(skel) <= 2 else "CVCV"
        local_ids, _ = self._ffbs_draw(
            fallback_skel, rng, allow_initial_geminates=gram.allow_initial_geminates
        )
        fb_segs = [
            self.consonants[lid] if ch == "C" else self.vowels[lid]
            for ch, lid in zip(fallback_skel, local_ids, strict=True)
        ]
        if not gram.allow_initial_geminates and fb_segs:
            fv0 = BIPA_INVENTORY.get(fb_segs[0]) or get_feature_vector(fb_segs[0])
            if fv0["syllabic"] == "-" and fv0["long"] == "+":
                degem = canonicalize_bipa_token(fb_segs[0].replace("ː", ""))
                if (
                    degem in self.consonants
                    and (BIPA_INVENTORY.get(degem) or get_feature_vector(degem))["long"] != "+"
                ):
                    fb_segs[0] = degem
                else:
                    non_gem = [
                        c
                        for c in self.consonants
                        if (BIPA_INVENTORY.get(c) or get_feature_vector(c))["long"] != "+"
                    ]
                    if non_gem:
                        fb_segs[0] = non_gem[int(rng.integers(0, len(non_gem)))]
        return tuple(fb_segs)


# ---------------------------------------------------------------------------
# Live-Lexicon Cluster-Tension Measurement (Track A Repair Hazard Boost)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LexiconClusterTension:
    """Live cluster-tension diagnostics on Track A ``core_lexicon``."""

    n_forms: int
    n_violation_forms: int
    n_heavy_ccc: int
    total_nc: int
    n_het_nc: int
    total_obs_obs: int
    n_voice_clash: int
    excess_het_nc: int
    excess_voice_clash: int
    excess_marked_clusters: int
    assimilation_family_mult: float
    de_repair_family_mult: float
    nasal_place_cand_mult: float
    voicing_assim_cand_mult: float
    anaptyxis_cand_mult: float
    simplification_cand_mult: float

    @property
    def is_elevated(self) -> bool:
        return self.excess_marked_clusters >= 3 or self.n_violation_forms >= 2


def _major_place_of_symbol(sym: str) -> str:
    fv = BIPA_INVENTORY.get(sym) or get_feature_vector(sym)
    ps: list[str] = []
    if fv["labial"] == "+":
        ps.append("LAB")
    if fv["coronal"] == "+":
        ps.append("COR")
    if fv["dorsal"] == "+":
        ps.append("DOR")
    return "+".join(ps) if ps else "OTHER"


def measure_lexicon_cluster_tension(
    forms: Sequence[WordForm],
    grammar: SyllabificationGrammar,
    *,
    baseline_het_nc_rate: float = 0.25,
    baseline_voice_clash_rate: float = 0.15,
) -> LexiconClusterTension:
    """Measure live excess cluster tension against the family's ``t = 0`` donor baseline.

    Pure function of ``forms`` and ``grammar``: reads Track A ``core_lexicon`` directly,
    immediately boosts repairs on subsequent draws of the same branch, inherits into
    daughter branches automatically, and decays to ``1.0`` once resolved.
    """
    n_forms = len(forms)
    if n_forms == 0:
        return LexiconClusterTension(
            n_forms=0,
            n_violation_forms=0,
            n_heavy_ccc=0,
            total_nc=0,
            n_het_nc=0,
            total_obs_obs=0,
            n_voice_clash=0,
            excess_het_nc=0,
            excess_voice_clash=0,
            excess_marked_clusters=0,
            assimilation_family_mult=1.0,
            de_repair_family_mult=1.0,
            nasal_place_cand_mult=1.0,
            voicing_assim_cand_mult=1.0,
            anaptyxis_cand_mult=1.0,
            simplification_cand_mult=1.0,
        )

    n_viol = 0
    n_heavy_ccc = 0
    total_nc = 0
    n_het_nc = 0
    total_obs_obs = 0
    n_voice_clash = 0

    for form in forms:
        if find_phonotactic_violations(form.slots, form.boundaries, grammar):
            n_viol += 1
        slots = form.slots
        cuts = {b.after_slot_index for b in form.boundaries if b.symbol == "+"}
        c_run = 0
        for i, s in enumerate(slots):
            fv = BIPA_INVENTORY.get(s.symbol) or get_feature_vector(s.symbol)
            if fv["syllabic"] == "-":
                c_run += 1
            else:
                if c_run >= 3:
                    n_heavy_ccc += 1
                c_run = 0
            if i in cuts:
                if c_run >= 3:
                    n_heavy_ccc += 1
                c_run = 0
                continue
            if i + 1 < len(slots):
                fv_n = BIPA_INVENTORY.get(slots[i + 1].symbol) or get_feature_vector(slots[i + 1].symbol)
                if fv["syllabic"] == "-" and fv_n["syllabic"] == "-":
                    is_nas_a = fv["sonorant"] == "+" and fv["nasal"] == "+"
                    is_obs_a = fv["sonorant"] == "-" and fv["consonantal"] == "+"
                    is_obs_b = fv_n["sonorant"] == "-" and fv_n["consonantal"] == "+"
                    if is_nas_a and is_obs_b:
                        total_nc += 1
                        pa = _major_place_of_symbol(s.symbol)
                        pb = _major_place_of_symbol(slots[i + 1].symbol)
                        if pa in ("LAB", "COR", "DOR") and pb in ("LAB", "COR", "DOR") and pa != pb:
                            n_het_nc += 1
                    elif is_obs_a and is_obs_b:
                        total_obs_obs += 1
                        if fv["voice"] != fv_n["voice"]:
                            n_voice_clash += 1
        if c_run >= 3:
            n_heavy_ccc += 1

    expected_het_nc = int(round(max(0.0, baseline_het_nc_rate) * total_nc))
    expected_vc = int(round(max(0.0, baseline_voice_clash_rate) * total_obs_obs))
    excess_het_nc = max(0, n_het_nc - expected_het_nc)
    excess_vc = max(0, n_voice_clash - expected_vc)
    excess_marked = excess_het_nc + excess_vc + n_heavy_ccc

    elevated = excess_marked >= 2 or n_viol >= 2
    if not elevated:
        return LexiconClusterTension(
            n_forms=n_forms,
            n_violation_forms=n_viol,
            n_heavy_ccc=n_heavy_ccc,
            total_nc=total_nc,
            n_het_nc=n_het_nc,
            total_obs_obs=total_obs_obs,
            n_voice_clash=n_voice_clash,
            excess_het_nc=excess_het_nc,
            excess_voice_clash=excess_vc,
            excess_marked_clusters=excess_marked,
            assimilation_family_mult=1.0,
            de_repair_family_mult=1.0,
            nasal_place_cand_mult=1.0,
            voicing_assim_cand_mult=1.0,
            anaptyxis_cand_mult=1.0,
            simplification_cand_mult=1.0,
        )

    # Smooth saturating boosts triggered strictly by excess tension.
    assim_drive = excess_het_nc + excess_vc
    struct_drive = n_viol + n_heavy_ccc
    assim_fam_mult = min(3.8, 1.0 + 0.50 * assim_drive) if assim_drive >= 1 else 1.0
    de_fam_mult = min(2.8, 1.0 + 0.35 * struct_drive) if struct_drive >= 2 else 1.0
    nasal_place_mult = min(8.0, 1.0 + 1.3 * excess_het_nc) if excess_het_nc >= 1 else 1.0
    voicing_mult = min(8.0, 1.0 + 1.3 * excess_vc) if excess_vc >= 1 else 1.0
    anaptyxis_mult = min(5.0, 1.0 + 0.8 * struct_drive) if struct_drive >= 2 else 1.0
    simpl_mult = min(5.0, 1.0 + 0.7 * struct_drive) if struct_drive >= 2 else 1.0

    return LexiconClusterTension(
        n_forms=n_forms,
        n_violation_forms=n_viol,
        n_heavy_ccc=n_heavy_ccc,
        total_nc=total_nc,
        n_het_nc=n_het_nc,
        total_obs_obs=total_obs_obs,
        n_voice_clash=n_voice_clash,
        excess_het_nc=excess_het_nc,
        excess_voice_clash=excess_vc,
        excess_marked_clusters=excess_marked,
        assimilation_family_mult=assim_fam_mult,
        de_repair_family_mult=de_fam_mult,
        nasal_place_cand_mult=nasal_place_mult,
        voicing_assim_cand_mult=voicing_mult,
        anaptyxis_cand_mult=anaptyxis_mult,
        simplification_cand_mult=simpl_mult,
    )


def has_marked_cluster_output(
    form: WordForm,
    grammar: SyllabificationGrammar | None = None,
) -> bool:
    """Return True if ``form`` contains a grammar violation, ``CCC+``, heterorganic ``NC``, or voicing clash."""
    if grammar is not None and find_phonotactic_violations(form.slots, form.boundaries, grammar):
        return True
    slots = form.slots
    cuts = {b.after_slot_index for b in form.boundaries if b.symbol == "+"}
    c_run = 0
    for i, s in enumerate(slots):
        fv = BIPA_INVENTORY.get(s.symbol) or get_feature_vector(s.symbol)
        if fv["syllabic"] == "-":
            c_run += 1
            if c_run >= 3:
                return True
        else:
            c_run = 0
        if i in cuts:
            c_run = 0
            continue
        if i + 1 < len(slots):
            fv_n = BIPA_INVENTORY.get(slots[i + 1].symbol) or get_feature_vector(slots[i + 1].symbol)
            if fv["syllabic"] == "-" and fv_n["syllabic"] == "-":
                is_nas_a = fv["sonorant"] == "+" and fv["nasal"] == "+"
                is_obs_a = fv["sonorant"] == "-" and fv["consonantal"] == "+"
                is_obs_b = fv_n["sonorant"] == "-" and fv_n["consonantal"] == "+"
                if is_nas_a and is_obs_b:
                    pa = _major_place_of_symbol(s.symbol)
                    pb = _major_place_of_symbol(slots[i + 1].symbol)
                    if pa in ("LAB", "COR", "DOR") and pb in ("LAB", "COR", "DOR") and pa != pb:
                        return True
                elif is_obs_a and is_obs_b and fv["voice"] != fv_n["voice"]:
                    return True
    return False


__all__ = [
    "CC_REL_NAMES",
    "CCC_FEAT_NAMES",
    "CODA_CLUSTER_CLASSES",
    "CODA_SINGLE_CLASSES",
    "CV_REL_NAMES",
    "LARYNGEAL_SYMBOLS",
    "ONSET_CLUSTER_CLASSES",
    "PHONOTACTIC_CONTEXTS",
    "SINOSPHERE_ALLOWED_CODAS",
    "SPLIT_ONSET_DIGRAPH_ARTIFACTS",
    "VV_REL_NAMES",
    "DonorEnvelope",
    "LexiconClusterTension",
    "PhonotacticSampler",
    "build_phi_matrix",
    "classify_coda_cc",
    "classify_onset_cc",
    "compute_ccc_features",
    "compute_psi_batch",
    "compute_psi_pair",
    "compute_symbol_props",
    "fit_bilinear_maxent",
    "has_marked_cluster_output",
    "is_coda_consonant_licensed",
    "lbfgs_minimize",
    "measure_lexicon_cluster_tension",
    "rel_names_for_ctx",
    "select_donor_envelope",
]
