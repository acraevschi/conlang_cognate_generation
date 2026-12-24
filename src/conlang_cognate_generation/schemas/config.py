"""Frozen Pydantic v2 simulation configuration and typological presets."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from conlang_cognate_generation.rng import SeedHierarchy
from conlang_cognate_generation.schemas.common import (
    AffixTonePolicy,
    EvaluationRegime,
    EvaluationView,
    LoanCognacyMode,
    MorphologyProfile,
    NoiseLevel,
    NonEmptyStr,
    NonNegFloat,
    PosFloat,
    PresetName,
    RuleFamily,
    SandhiRegime,
    SynthPhyloModel,
    ToneDomain,
    UnitFloat,
    validate_safe_identifier,
)


class TreeConfig(SynthPhyloModel):
    """Time-calibrated phylogeny and polytomy parameters."""

    num_leaves: int = Field(default=12, ge=3, le=200)
    root_depth_ky: float = Field(default=4.0, gt=0.1, le=20.0)
    birth_rate: PosFloat = Field(default=0.30)
    death_rate: NonNegFloat = Field(default=0.05)
    polytomy_probability: float = Field(default=0.08, ge=0.0, le=0.5)
    max_polytomy_degree: int = Field(default=4, ge=3, le=8)
    min_branch_length_ky: PosFloat = Field(default=0.15)
    include_outgroup: bool = False

    @model_validator(mode="after")
    def _validate_rates(self) -> TreeConfig:
        if self.min_branch_length_ky >= self.root_depth_ky:
            raise ValueError("min_branch_length_ky must be strictly less than root_depth_ky")
        return self


class GeographyRateConfig(SynthPhyloModel):
    """Bounded 2D Ornstein-Uhlenbeck habitat, island jumps, and shifted lognormal clock.

    Branch evolutionary rates follow the shifted lognormal hyperdistribution:
    ``log r_e ~ Normal(mu_0 - beta_iso * s_e, sigma_clock^2)``, optionally
    mean-normalized across contemporaneous branches. Coordinates stay strictly
    internal / in ``truth/`` and are never exposed in blind ``languages.csv``.
    """

    ou_theta: PosFloat = Field(default=0.35)
    ou_sigma: PosFloat = Field(default=1.2)
    domain_radius: PosFloat = Field(default=10.0)
    island_jump_probability: UnitFloat = Field(default=0.12)
    island_jump_distance: NonNegFloat = Field(default=6.0)
    contact_bandwidth: PosFloat = Field(default=2.5)
    mu_0: float = Field(default=0.0)
    beta_iso: NonNegFloat = Field(default=0.45)
    sigma_clock: NonNegFloat = Field(default=0.35)
    piecewise_rate_epoch_ky: PosFloat = Field(default=1.25)
    mean_preserving_rate_norm: bool = True
    expose_geography_in_truth: bool = True
    prestige_drift_sigma: NonNegFloat = Field(default=0.45)
    basal_island_isolate: bool = False


class PhonologyConfig(SynthPhyloModel):
    """Root inventory bounds, per-family rule-family Dirichlet, and Wedel homeostasis."""

    consonant_inventory_min: int = Field(default=14, ge=6, le=80)
    consonant_inventory_max: int = Field(default=32, ge=8, le=100)
    vowel_inventory_min: int = Field(default=4, ge=3, le=30)
    vowel_inventory_max: int = Field(default=10, ge=3, le=35)
    rule_rate_per_ky: float = Field(default=3.5, ge=0.0, le=30.0)
    rule_rate_sigma_log: NonNegFloat = Field(default=0.0)
    natural_class_rule_probability: UnitFloat = Field(default=0.45)
    dirichlet_concentration: PosFloat = Field(default=0.5)
    clade_dirichlet_drift_kappa: NonNegFloat = Field(default=15.0)
    target_word_length_segments: PosFloat = Field(default=5.0)
    rule_family_alpha: dict[RuleFamily, PosFloat] | None = None
    wedel_functional_load_strength: float = Field(default=0.65, ge=0.0, le=5.0)
    homeostasis_min_consonants: int = Field(default=10, ge=5)
    homeostasis_min_vowels: int = Field(default=3, ge=2)
    homeostasis_max_inventory: int = Field(default=65, ge=15)
    chain_shift_probability: UnitFloat = Field(default=0.22)
    erosion_compounding_threshold_segments: float = Field(default=2.8, ge=1.5)
    initial_max_onset: int | None = Field(default=None, ge=1, le=3)
    initial_max_coda: int | None = Field(default=None, ge=0, le=3)
    syllable_drift_rate_per_ky: NonNegFloat = Field(default=0.18)
    areal_phon_coupling_strength: NonNegFloat = Field(default=0.35)
    linkage_window_ky: NonNegFloat = Field(default=0.35)
    linkage_radius: PosFloat = Field(default=2.5)
    linkage_sharing_prob: UnitFloat = Field(default=0.35)
    leaf_stress_transcription_probability: UnitFloat = Field(default=0.35)

    @model_validator(mode="after")
    def _validate_bounds(self) -> PhonologyConfig:
        if self.consonant_inventory_min > self.consonant_inventory_max:
            raise ValueError("consonant_inventory_min must be <= consonant_inventory_max")
        if self.vowel_inventory_min > self.vowel_inventory_max:
            raise ValueError("vowel_inventory_min must be <= vowel_inventory_max")
        if self.homeostasis_min_consonants + self.homeostasis_min_vowels > self.homeostasis_max_inventory:
            raise ValueError("homeostasis min consonants + min vowels exceeds homeostasis_max_inventory")
        if self.consonant_inventory_min + self.vowel_inventory_min > self.homeostasis_max_inventory:
            raise ValueError(
                "consonant_inventory_min + vowel_inventory_min exceeds homeostasis_max_inventory"
            )
        if self.homeostasis_min_consonants > self.consonant_inventory_max:
            raise ValueError("homeostasis_min_consonants must be <= consonant_inventory_max")
        if self.homeostasis_min_vowels > self.vowel_inventory_max:
            raise ValueError("homeostasis_min_vowels must be <= vowel_inventory_max")
        if self.rule_family_alpha is not None and len(self.rule_family_alpha) == 0:
            raise ValueError("rule_family_alpha must not be empty when specified")
        return self


class ProsodyToneConfig(SynthPhyloModel):
    """Stress, unified CTMC tonogenesis/registrogenesis/tonoexodus, and tonal phonotactics."""

    # --- Initial t=0 mode & backward-compatible legacy fields ---
    initial_tone_mode: Literal["prior", "atonal", "simple", "complex"] = "atonal"
    initial_tone_domain: ToneDomain | None = None
    initial_tonal: bool = False
    initial_tone_count: int | None = Field(default=0, ge=0, le=8)
    affix_tone_policy: AffixTonePolicy | None = None
    sandhi_regime: SandhiRegime | None = None

    # --- Legacy probability knobs (100% backward-compatible) ---
    tonogenesis_probability: UnitFloat = Field(default=0.20)
    registrogenesis_probability: UnitFloat = Field(default=0.15)
    tone_contour_drift_rate: NonNegFloat = Field(default=0.25)

    # --- Unified state-conditioned diachronic base rates (per ky, before lexical preconditions) ---
    base_coda_tonogenesis_rate_per_ky: NonNegFloat = Field(default=0.036)
    base_denovo_registrogenesis_rate_per_ky: NonNegFloat = Field(default=0.014)
    base_secondary_split_rate_per_ky: NonNegFloat = Field(default=0.075)
    base_tone_drift_rate_per_ky: NonNegFloat = Field(default=0.20)
    base_tone_merger_rate_per_ky: NonNegFloat = Field(default=0.095)
    base_tonoexodus_rate_per_ky: NonNegFloat = Field(default=0.032)
    base_direct_tone_collapse_rate_per_ky: NonNegFloat = Field(default=0.005)

    # --- Structural precondition gates ---
    min_laryngeal_coda_load: UnitFloat = Field(default=0.012)
    min_voiced_obstruent_onset_load: UnitFloat = Field(default=0.03)
    areal_tone_coupling_strength: NonNegFloat = Field(default=1.0)

    # --- Intra-word phonotactics & TBU limits ---
    max_targets_per_tbu: int = Field(default=3, ge=1, le=3)
    float_dock_direction: Literal["left", "right"] = "left"
    stress_system: Literal["initial", "penultimate", "final", "weight_sensitive", "lexical", "none"] = "penultimate"
    standalone_stress_shift_rate_per_ky: NonNegFloat = Field(default=0.14)
    enforce_ocp_and_sandhi: bool = True
    enforce_checked_syllable_licensing: bool = True
    enforce_contour_crowding_simplification: bool = True
    keep_reduced_presyllables_toneless: bool = True

    @model_validator(mode="after")
    def _validate_initial_tone(self) -> ProsodyToneConfig:
        fields_set = self.model_fields_set
        mode_set = "initial_tone_mode" in fields_set
        tonal_set = "initial_tonal" in fields_set
        count_set = "initial_tone_count" in fields_set

        mode = self.initial_tone_mode
        tonal = self.initial_tonal
        count = self.initial_tone_count

        if tonal_set and not mode_set:
            if tonal:
                if count is None:
                    count = 4
                    object.__setattr__(self, "initial_tone_count", count)
                if count < 2:
                    raise ValueError("initial_tonal=True requires initial_tone_count >= 2")
                mode = "simple" if count == 2 else "complex"
                object.__setattr__(self, "initial_tone_mode", mode)
            else:
                if count is None:
                    count = 0
                    object.__setattr__(self, "initial_tone_count", count)
                if count != 0:
                    raise ValueError("initial_tonal=False requires initial_tone_count == 0")
                mode = "atonal"
                object.__setattr__(self, "initial_tone_mode", mode)
        elif mode_set:
            if mode == "atonal":
                if tonal_set and tonal:
                    raise ValueError("initial_tone_mode='atonal' conflicts with initial_tonal=True")
                object.__setattr__(self, "initial_tonal", False)
                if count is None:
                    count = 0
                    object.__setattr__(self, "initial_tone_count", 0)
                if count != 0:
                    raise ValueError("initial_tone_mode='atonal' requires initial_tone_count == 0")
            elif mode == "simple":
                if tonal_set and not tonal:
                    raise ValueError(
                        "initial_tone_mode='simple' conflicts with initial_tonal=False"
                    )
                object.__setattr__(self, "initial_tonal", True)
                if not count_set or count is None:
                    count = 2
                    object.__setattr__(self, "initial_tone_count", count)
                if count not in (1, 2):
                    raise ValueError(
                        f"initial_tone_mode='simple' requires initial_tone_count in {{1, 2}}, got {count}"
                    )
            elif mode == "complex":
                if tonal_set and not tonal:
                    raise ValueError(
                        "initial_tone_mode='complex' conflicts with initial_tonal=False"
                    )
                object.__setattr__(self, "initial_tonal", True)
                if not count_set or count is None:
                    count = 4
                    object.__setattr__(self, "initial_tone_count", count)
                if count < 3:
                    raise ValueError(
                        f"initial_tone_mode='complex' requires initial_tone_count >= 3, got {count}"
                    )
            else:
                # mode == "prior": root tone regime sampled at t=0 from WALS 13A
                if tonal_set and tonal:
                    raise ValueError("initial_tone_mode='prior' conflicts with initial_tonal=True")
                object.__setattr__(self, "initial_tonal", False)
                if count is None:
                    count = 0
                    object.__setattr__(self, "initial_tone_count", 0)
                if count != 0:
                    raise ValueError(
                        f"initial_tone_mode='prior' conflicts with non-zero initial_tone_count={count}"
                    )
        else:
            if count is None:
                count = 0
                object.__setattr__(self, "initial_tone_count", 0)
            if count != 0:
                raise ValueError("initial_tonal=False requires initial_tone_count == 0")

        domain = self.initial_tone_domain
        if domain is not None:
            simple_only_domains = (
                ToneDomain.WORD_CULMINATIVE,
                ToneDomain.WORD_MELODY,
                ToneDomain.SYLLABLE_PRIVATIVE,
            )
            if mode == "atonal" and domain is not ToneDomain.NONE:
                raise ValueError(
                    f"initial_tone_mode='atonal' conflicts with initial_tone_domain={domain.value!r}"
                )
            if mode == "simple":
                if domain is ToneDomain.NONE:
                    raise ValueError(
                        "initial_tone_mode='simple' conflicts with initial_tone_domain='none'"
                    )
                if domain is ToneDomain.OMNISYLLABIC_CONTOUR:
                    raise ValueError(
                        "initial_tone_mode='simple' conflicts with initial_tone_domain='omnisyllabic_contour'"
                    )
            if mode == "complex":
                if domain is ToneDomain.NONE:
                    raise ValueError(
                        "initial_tone_mode='complex' conflicts with initial_tone_domain='none'"
                    )
                if domain in simple_only_domains:
                    raise ValueError(
                        f"initial_tone_mode='complex' conflicts with simple-only initial_tone_domain={domain.value!r}"
                    )

        if self.max_targets_per_tbu == 1 and count is not None and count > 5:
            raise ValueError(
                "max_targets_per_tbu=1 supports at most 5 distinct single-digit Chao level tones "
                f"(initial_tone_count={count} > 5)"
            )

        # Backward-compatible rate scaling when legacy probability knobs were explicitly supplied
        if (
            "tonogenesis_probability" in fields_set
            and "base_coda_tonogenesis_rate_per_ky" not in fields_set
        ):
            scale = float(self.tonogenesis_probability) / 0.20
            object.__setattr__(
                self, "base_coda_tonogenesis_rate_per_ky", round(0.036 * scale, 6)
            )
        if "registrogenesis_probability" in fields_set:
            scale = float(self.registrogenesis_probability) / 0.15
            if "base_denovo_registrogenesis_rate_per_ky" not in fields_set:
                object.__setattr__(
                    self, "base_denovo_registrogenesis_rate_per_ky", round(0.014 * scale, 6)
                )
            if "base_secondary_split_rate_per_ky" not in fields_set:
                object.__setattr__(
                    self, "base_secondary_split_rate_per_ky", round(0.075 * scale, 6)
                )
        if (
            "tone_contour_drift_rate" in fields_set
            and "base_tone_drift_rate_per_ky" not in fields_set
        ):
            scale = float(self.tone_contour_drift_rate) / 0.25
            object.__setattr__(self, "base_tone_drift_rate_per_ky", round(0.20 * scale, 6))

        return self


class MorphologyConfig(SynthPhyloModel):
    """1–12-cell noun/verb inflectional paradigms, diachronic feature CTMCs, E–I coupling, and analogy."""

    profile: MorphologyProfile = MorphologyProfile.AGGLUTINATIVE
    noun_paradigm_cells: int = Field(default=4, ge=1, le=12)
    verb_paradigm_cells: int = Field(default=5, ge=1, le=12)
    num_inflectional_classes: int = Field(default=2, ge=1, le=3)
    affix_innovation_rate_per_ky: NonNegFloat = Field(default=0.35)
    boundary_fusion_rate_per_ky: NonNegFloat = Field(default=0.30)
    analogical_leveling_rate_per_ky: NonNegFloat = Field(default=0.40)
    citation_shift_rate_per_ky: NonNegFloat = Field(default=0.12)
    reduplication_rate_per_ky: NonNegFloat = Field(default=0.08)
    class_migration_rate_per_ky: NonNegFloat = Field(default=0.22)
    class_contagion_strength: NonNegFloat = Field(default=1.5)
    grammaticalization_probability: UnitFloat = Field(default=0.65)
    paradigm_evolution_enabled: bool = True
    allow_isolating_grammaticalization: bool = False
    feature_gain_rate_per_ky: NonNegFloat = Field(default=0.28)
    feature_loss_rate_per_ky: NonNegFloat = Field(default=0.24)
    max_paradigm_cells: int = Field(default=10, ge=1, le=16)
    e_i_coupling_strength: NonNegFloat = Field(default=0.90)
    cell_count_analogy_exponent: NonNegFloat = Field(default=1.15)
    export_paradigms: bool = False

    @model_validator(mode="after")
    def _validate_profile_cells(self) -> MorphologyConfig:
        if self.profile is MorphologyProfile.ISOLATING:
            if self.noun_paradigm_cells != 1 or self.verb_paradigm_cells != 1:
                raise ValueError(
                    "MorphologyProfile.ISOLATING requires noun_paradigm_cells=1 and verb_paradigm_cells=1"
                )
            if "num_inflectional_classes" not in self.model_fields_set:
                object.__setattr__(self, "num_inflectional_classes", 1)
            elif self.num_inflectional_classes > 1:
                raise ValueError(
                    "MorphologyProfile.ISOLATING requires num_inflectional_classes=1"
                )
        else:
            if not (2 <= self.noun_paradigm_cells <= 12):
                raise ValueError(
                    f"{self.profile.value} profile requires noun_paradigm_cells in 2..12, "
                    f"got {self.noun_paradigm_cells}"
                )
            if not (2 <= self.verb_paradigm_cells <= 12):
                raise ValueError(
                    f"{self.profile.value} profile requires verb_paradigm_cells in 2..12, "
                    f"got {self.verb_paradigm_cells}"
                )
            if self.noun_paradigm_cells > self.max_paradigm_cells:
                raise ValueError(
                    f"noun_paradigm_cells ({self.noun_paradigm_cells}) must be <= "
                    f"max_paradigm_cells ({self.max_paradigm_cells})"
                )
            if self.verb_paradigm_cells > self.max_paradigm_cells:
                raise ValueError(
                    f"verb_paradigm_cells ({self.verb_paradigm_cells}) must be <= "
                    f"max_paradigm_cells ({self.max_paradigm_cells})"
                )
        return self


class LexiconConfig(SynthPhyloModel):
    """Core concept wordlist, 3x latent semantic-shift pool, and synonymy parameters."""

    num_core_concepts: int = Field(default=100, ge=10, le=1000)
    latent_pool_multiplier: int = Field(default=3, ge=1, le=10)
    base_replacement_rate_per_ky: NonNegFloat = Field(default=0.14)
    shift_prob_pool: UnitFloat = Field(default=0.65)
    shift_prob_compound: UnitFloat = Field(default=0.25)
    shift_prob_coinage: UnitFloat = Field(default=0.10)
    synonymy_rate: float = Field(default=0.0724, ge=0.0, le=0.5)
    prefer_stable_core_for_small_lexicons: bool = True
    debug_glosses: bool = False
    initial_derivation_rate: UnitFloat = Field(default=0.0)
    initial_colexification_rate: UnitFloat = Field(default=0.0)
    core_colex_shift_fraction: UnitFloat = Field(default=0.12)

    @property
    def total_proto_lexemes(self) -> int:
        """Total proto-lexicon size ``N_core + latent_pool_multiplier * N_core``."""
        return self.num_core_concepts * (1 + self.latent_pool_multiplier)

    @model_validator(mode="after")
    def _validate_shift_probs(self) -> LexiconConfig:
        total = self.shift_prob_pool + self.shift_prob_compound + self.shift_prob_coinage
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                "shift_prob_pool + shift_prob_compound + shift_prob_coinage must sum to 1.0, "
                f"got {total:.6f}"
            )
        return self


class BorrowingConfig(SynthPhyloModel):
    """ContacTrees contemporaneous horizontal borrowing calibrated to WOLD/Bowern/IE."""

    enabled: bool = True
    lognormal_mu: float = Field(default=math.log(1.5))
    lognormal_sigma: NonNegFloat = Field(default=1.0)
    spatial_decay_scale: PosFloat = Field(default=2.5)
    external_substrate_rate_per_100_ky: NonNegFloat = Field(default=0.35)
    loan_cognacy_mode: LoanCognacyMode = LoanCognacyMode.STRATIFIED
    cryptic_loan_age_fraction: UnitFloat = Field(default=0.35)
    shared_turnover_coupling: UnitFloat = Field(default=0.70)
    nativize_segments: bool = True
    phonotactic_repair_mode: Literal["auto", "epenthesis", "deletion", "off"] = "auto"
    marginal_phoneme_import_prob: UnitFloat = Field(default=0.18)
    marginal_phonologization_threshold: int = Field(default=3, ge=1, le=20)
    prestige_asymmetry_strength: NonNegFloat = Field(default=0.85)
    wanderwort_relay_prob: UnitFloat = Field(default=0.22)


class NoiseConfig(SynthPhyloModel):
    """Leaf/diffusion micro-noise presets (`sterile`, `light_default`, `fieldwork_noisy`)."""

    level: NoiseLevel = NoiseLevel.LIGHT_DEFAULT
    leaf_word_noise_rate: float = Field(default=0.025, ge=0.0, le=0.5)
    lexical_diffusion_exception_rate: float = Field(default=0.012, ge=0.0, le=0.5)
    transcription_slip_rate: float = Field(default=0.010, ge=0.0, le=0.5)
    cognate_lumping_error_rate: float = Field(default=0.003, ge=0.0, le=0.2)

    @classmethod
    def for_level(cls, level: NoiseLevel) -> NoiseConfig:
        """Return canonical micro-noise parameters for a named ``NoiseLevel``."""
        if level is NoiseLevel.STERILE:
            return cls(
                level=NoiseLevel.STERILE,
                leaf_word_noise_rate=0.0,
                lexical_diffusion_exception_rate=0.0,
                transcription_slip_rate=0.0,
                cognate_lumping_error_rate=0.0,
            )
        if level is NoiseLevel.LIGHT_DEFAULT:
            return cls(
                level=NoiseLevel.LIGHT_DEFAULT,
                leaf_word_noise_rate=0.025,
                lexical_diffusion_exception_rate=0.012,
                transcription_slip_rate=0.010,
                cognate_lumping_error_rate=0.003,
            )
        return cls(
            level=NoiseLevel.FIELDWORK_NOISY,
            leaf_word_noise_rate=0.080,
            lexical_diffusion_exception_rate=0.035,
            transcription_slip_rate=0.035,
            cognate_lumping_error_rate=0.010,
        )

    @model_validator(mode="before")
    @classmethod
    def _apply_level_defaults(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("level"), NoiseLevel):
            level = data["level"]
            defaults_by_level = {
                NoiseLevel.STERILE: {
                    "leaf_word_noise_rate": 0.0,
                    "lexical_diffusion_exception_rate": 0.0,
                    "transcription_slip_rate": 0.0,
                    "cognate_lumping_error_rate": 0.0,
                },
                NoiseLevel.LIGHT_DEFAULT: {
                    "leaf_word_noise_rate": 0.025,
                    "lexical_diffusion_exception_rate": 0.012,
                    "transcription_slip_rate": 0.010,
                    "cognate_lumping_error_rate": 0.003,
                },
                NoiseLevel.FIELDWORK_NOISY: {
                    "leaf_word_noise_rate": 0.080,
                    "lexical_diffusion_exception_rate": 0.035,
                    "transcription_slip_rate": 0.035,
                    "cognate_lumping_error_rate": 0.010,
                },
            }
            level_defaults = defaults_by_level[level]
            merged = dict(data)
            for key, default_val in level_defaults.items():
                if key not in merged:
                    merged[key] = default_val
            return merged
        return data

    @model_validator(mode="after")
    def _validate_sterile_zero(self) -> NoiseConfig:
        if self.level is NoiseLevel.STERILE and (
            self.leaf_word_noise_rate > 0.0
            or self.lexical_diffusion_exception_rate > 0.0
            or self.transcription_slip_rate > 0.0
            or self.cognate_lumping_error_rate > 0.0
        ):
            raise ValueError("NoiseLevel.STERILE requires all noise rates to be 0.0")
        return self


class OracleConfig(SynthPhyloModel):
    """Multi-level identifiability oracle configuration."""

    enabled: bool = True
    k_max_alternatives: int = Field(default=4, ge=1, le=16)
    max_zero_reflex_subset: int = Field(default=4, ge=0, le=8)
    compute_level_ii: bool = True
    compute_paradigm_comparison: bool = True
    default_adapter_view: EvaluationView = EvaluationView.RAW_TOKENS
    default_adapter_regime: EvaluationRegime = EvaluationRegime.BLIND_SUBTREE_ONLY


class SimulationConfig(SynthPhyloModel):
    """Complete immutable configuration for one SynthPhylo synthetic family generation run."""

    family_id: NonEmptyStr = "SYNTH_FAM_001"
    seed: int = Field(default=42, ge=0)
    preset: PresetName = PresetName.STANDARD
    tree: TreeConfig = Field(default_factory=TreeConfig)
    geography_rate: GeographyRateConfig = Field(default_factory=GeographyRateConfig)
    phonology: PhonologyConfig = Field(default_factory=PhonologyConfig)
    prosody_tone: ProsodyToneConfig = Field(default_factory=ProsodyToneConfig)
    morphology: MorphologyConfig = Field(default_factory=MorphologyConfig)
    lexicon: LexiconConfig = Field(default_factory=LexiconConfig)
    borrowing: BorrowingConfig = Field(default_factory=BorrowingConfig)
    noise: NoiseConfig = Field(default_factory=NoiseConfig)
    oracle: OracleConfig = Field(default_factory=OracleConfig)
    emit_workbench_payload: bool = False

    @field_validator("family_id", mode="after")
    @classmethod
    def _check_family_id(cls, value: str) -> str:
        return validate_safe_identifier(value, field_name="family_id")

    @classmethod
    def from_preset(
        cls,
        preset: PresetName | str,
        *,
        family_id: str | None = None,
        seed: int | None = None,
        **overrides: Any,
    ) -> SimulationConfig:
        """Construct a validated ``SimulationConfig`` from a built-in preset (including ``open``)."""
        preset_enum = preset if isinstance(preset, PresetName) else PresetName(preset)
        if preset_enum is PresetName.OPEN:
            return sample_open_simulation_config(
                seed=42 if seed is None else seed,
                family_id=family_id,
                **overrides,
            )
        base_kwargs: dict[str, Any] = _PRESET_BUILDERS[preset_enum]()
        base_kwargs["preset"] = preset_enum
        if family_id is not None:
            base_kwargs["family_id"] = family_id
        if seed is not None:
            base_kwargs["seed"] = seed
        if (
            preset_enum is PresetName.FUSIONAL_PARADIGMATIC
            and "prosody_tone" not in overrides
        ):
            eff_seed = int(base_kwargs["seed"])
            rng_fus = SeedHierarchy(eff_seed).generator("fusional_config", subkey="stress_system")
            if float(rng_fus.random()) < 0.25:
                base_kwargs["prosody_tone"] = base_kwargs["prosody_tone"].model_copy(
                    update={"stress_system": "lexical"}
                )
        base_kwargs.update(overrides)
        return cls(**base_kwargs)


def _clip_lognormal(
    rng: Any,
    median: float,
    sigma: float,
    low: float,
    high: float,
) -> float:
    val = float(rng.lognormal(math.log(median), sigma))
    return round(min(high, max(low, val)), 4)


def sample_open_simulation_config(
    seed: int = 42,
    *,
    family_id: str | None = None,
    **overrides: Any,
) -> SimulationConfig:
    """Sample a Layer-1 continuous empirical proto-trait ``SimulationConfig`` (``PresetName.OPEN``).

    Draws initial morphological profile, paradigm cell counts, continuous morphological
    rates, initial stress system, 2D spatial/contact parameters, and borrowing intensity
    from empirical cross-linguistic hyperpriors without rigid macro-typological locks.
    Root tone regime is left on ``initial_tone_mode="prior"`` (WALS 13A draw at ``t = 0``),
    and phonological rates use heterotachous ``rule_rate_sigma_log=0.35`` with diffuse
    ``dirichlet_concentration=0.5``.
    """
    rng = SeedHierarchy(seed).generator("open_config", subkey="layer1_proto_traits")

    # 1. Morphology profile & continuous empirical rates
    morph_profiles = (
        MorphologyProfile.ISOLATING,
        MorphologyProfile.AGGLUTINATIVE,
        MorphologyProfile.FUSIONAL,
    )
    profile = morph_profiles[int(rng.choice(3, p=(0.22, 0.48, 0.30)))]
    if profile is MorphologyProfile.ISOLATING:
        morphology = MorphologyConfig(
            profile=profile,
            noun_paradigm_cells=1,
            verb_paradigm_cells=1,
            num_inflectional_classes=1,
            affix_innovation_rate_per_ky=_clip_lognormal(rng, 0.08, 0.35, 0.02, 0.25),
            boundary_fusion_rate_per_ky=_clip_lognormal(rng, 0.35, 0.35, 0.10, 0.75),
            analogical_leveling_rate_per_ky=_clip_lognormal(rng, 0.05, 0.35, 0.01, 0.15),
            citation_shift_rate_per_ky=0.0,
            reduplication_rate_per_ky=_clip_lognormal(rng, 0.10, 0.45, 0.02, 0.30),
            export_paradigms=False,
        )
    elif profile is MorphologyProfile.AGGLUTINATIVE:
        morphology = MorphologyConfig(
            profile=profile,
            noun_paradigm_cells=int(rng.choice((4, 5))),
            verb_paradigm_cells=int(rng.choice((4, 5))),
            num_inflectional_classes=int(rng.choice((2, 3), p=(0.65, 0.35))),
            affix_innovation_rate_per_ky=_clip_lognormal(rng, 0.35, 0.35, 0.12, 0.80),
            boundary_fusion_rate_per_ky=_clip_lognormal(rng, 0.28, 0.35, 0.08, 0.70),
            analogical_leveling_rate_per_ky=_clip_lognormal(rng, 0.35, 0.35, 0.10, 0.85),
            citation_shift_rate_per_ky=_clip_lognormal(rng, 0.12, 0.40, 0.02, 0.35),
            reduplication_rate_per_ky=_clip_lognormal(rng, 0.08, 0.45, 0.01, 0.25),
            export_paradigms=False,
        )
    else:
        morphology = MorphologyConfig(
            profile=profile,
            noun_paradigm_cells=int(rng.choice((4, 5, 6))),
            verb_paradigm_cells=int(rng.choice((4, 5, 6))),
            num_inflectional_classes=int(rng.choice((2, 3), p=(0.30, 0.70))),
            affix_innovation_rate_per_ky=_clip_lognormal(rng, 0.42, 0.35, 0.15, 0.90),
            boundary_fusion_rate_per_ky=_clip_lognormal(rng, 0.50, 0.35, 0.18, 1.00),
            analogical_leveling_rate_per_ky=_clip_lognormal(rng, 0.55, 0.35, 0.18, 1.10),
            citation_shift_rate_per_ky=_clip_lognormal(rng, 0.20, 0.40, 0.04, 0.50),
            reduplication_rate_per_ky=_clip_lognormal(rng, 0.06, 0.45, 0.01, 0.20),
            export_paradigms=False,
        )

    # 2. Initial stress system (weakly coupled to isolating morphology, never hard-locked;
    # ~15-20% free "lexical" stress enabling authentic PIE -> Germanic Verner's Law trajectories)
    stress_options: tuple[
        Literal["initial", "penultimate", "final", "weight_sensitive", "lexical", "none"], ...
    ] = (
        "penultimate",
        "initial",
        "weight_sensitive",
        "lexical",
        "final",
        "none",
    )
    stress_probs = (
        (0.20, 0.16, 0.14, 0.15, 0.12, 0.23)
        if profile is MorphologyProfile.ISOLATING
        else (0.24, 0.20, 0.16, 0.18, 0.12, 0.10)
    )
    stress_system = stress_options[int(rng.choice(len(stress_options), p=stress_probs))]

    # 3. Continuous 2D geography & horizontal contact regime
    domain_radius = _clip_lognormal(rng, 8.0, 0.35, 3.5, 20.0)
    island_jump_prob = round(min(0.65, max(0.0, float(rng.beta(1.5, 8.5)))), 4)
    borrowing_mu = round(
        min(math.log(8.0), max(math.log(0.3), float(rng.normal(math.log(1.5), 0.45)))),
        4,
    )

    # 4. Syllable-template (WALS 12A), areal coupling, and dialect-linkage priors
    syllable_templates = ((1, 0), (1, 1), (2, 1), (2, 2))
    initial_max_onset, initial_max_coda = syllable_templates[
        int(rng.choice(4, p=(0.18, 0.34, 0.26, 0.22)))
    ]
    areal_phon_coupling_strength = round(float(rng.uniform(0.15, 0.65)), 4)
    linkage_sharing_prob = round(float(rng.uniform(0.20, 0.50)), 4)

    # 5. v0.4 Diachronic paradigm evolution & E-I aware root draws (appended after v0.3 RNG draws)
    if profile is MorphologyProfile.ISOLATING:
        iso_gain_rate = _clip_lognormal(rng, 0.14, 0.30, 0.05, 0.30)
        iso_loss_rate = _clip_lognormal(rng, 0.22, 0.30, 0.08, 0.50)
        iso_max_cells = int(rng.choice((4, 5, 6), p=(0.50, 0.35, 0.15)))
        morphology = MorphologyConfig(
            **{
                **morphology.model_dump(),
                "paradigm_evolution_enabled": True,
                "allow_isolating_grammaticalization": True,
                "feature_gain_rate_per_ky": iso_gain_rate,
                "feature_loss_rate_per_ky": iso_loss_rate,
                "max_paradigm_cells": iso_max_cells,
            }
        )
    elif profile is MorphologyProfile.AGGLUTINATIVE:
        if morphology.num_inflectional_classes == 2:
            agg_noun_cells = int(rng.choice((4, 5, 6, 7, 8), p=(0.20, 0.26, 0.24, 0.18, 0.12)))
            agg_verb_cells = int(rng.choice((4, 5, 6, 7, 8), p=(0.20, 0.26, 0.24, 0.18, 0.12)))
        else:
            agg_noun_cells = int(rng.choice((4, 5, 6), p=(0.45, 0.35, 0.20)))
            agg_verb_cells = int(rng.choice((4, 5, 6), p=(0.45, 0.35, 0.20)))
        agg_gain_rate = _clip_lognormal(rng, 0.30, 0.30, 0.12, 0.65)
        agg_loss_rate = _clip_lognormal(rng, 0.22, 0.30, 0.08, 0.55)
        agg_max_cells = max(
            int(rng.choice((8, 10, 12), p=(0.30, 0.45, 0.25))),
            agg_noun_cells,
            agg_verb_cells,
        )
        morphology = MorphologyConfig(
            **{
                **morphology.model_dump(),
                "noun_paradigm_cells": agg_noun_cells,
                "verb_paradigm_cells": agg_verb_cells,
                "paradigm_evolution_enabled": True,
                "feature_gain_rate_per_ky": agg_gain_rate,
                "feature_loss_rate_per_ky": agg_loss_rate,
                "max_paradigm_cells": agg_max_cells,
            }
        )
    else:
        if morphology.num_inflectional_classes == 3:
            fus_noun_cells = int(rng.choice((3, 4, 5), p=(0.35, 0.40, 0.25)))
            fus_verb_cells = int(rng.choice((3, 4, 5), p=(0.35, 0.40, 0.25)))
        else:
            fus_noun_cells = int(rng.choice((3, 4, 5, 6), p=(0.15, 0.35, 0.30, 0.20)))
            fus_verb_cells = int(rng.choice((3, 4, 5, 6), p=(0.15, 0.35, 0.30, 0.20)))
        fus_gain_rate = _clip_lognormal(rng, 0.22, 0.30, 0.08, 0.50)
        fus_loss_rate = _clip_lognormal(rng, 0.28, 0.30, 0.10, 0.65)
        fus_max_cells = max(
            int(rng.choice((8, 10, 12), p=(0.45, 0.40, 0.15))),
            fus_noun_cells,
            fus_verb_cells,
        )
        morphology = MorphologyConfig(
            **{
                **morphology.model_dump(),
                "noun_paradigm_cells": fus_noun_cells,
                "verb_paradigm_cells": fus_verb_cells,
                "paradigm_evolution_enabled": True,
                "feature_gain_rate_per_ky": fus_gain_rate,
                "feature_loss_rate_per_ky": fus_loss_rate,
                "max_paradigm_cells": fus_max_cells,
            }
        )

    rng_depth = SeedHierarchy(seed).generator("open_config", subkey="root_depth")
    open_root_depth_ky = round(float(rng_depth.uniform(3.2, 3.5)), 2)

    base_kwargs: dict[str, Any] = {
        "family_id": family_id if family_id is not None else f"SYNTH_OPEN_{seed:03d}",
        "seed": seed,
        "preset": PresetName.OPEN,
        "tree": TreeConfig(num_leaves=12, root_depth_ky=open_root_depth_ky),
        "geography_rate": GeographyRateConfig(
            domain_radius=domain_radius,
            island_jump_probability=island_jump_prob,
            piecewise_rate_epoch_ky=1.25,
        ),
        "phonology": PhonologyConfig(
            consonant_inventory_min=10,
            consonant_inventory_max=45,
            vowel_inventory_min=3,
            vowel_inventory_max=18,
            rule_rate_per_ky=3.5,
            rule_rate_sigma_log=0.35,
            natural_class_rule_probability=0.45,
            dirichlet_concentration=0.5,
            clade_dirichlet_drift_kappa=15.0,
            target_word_length_segments=5.0,
            initial_max_onset=initial_max_onset,
            initial_max_coda=initial_max_coda,
            areal_phon_coupling_strength=areal_phon_coupling_strength,
            linkage_sharing_prob=linkage_sharing_prob,
        ),
        "prosody_tone": ProsodyToneConfig(
            initial_tone_mode="prior",
            stress_system=stress_system,
            areal_tone_coupling_strength=1.0,
        ),
        "morphology": morphology,
        "lexicon": LexiconConfig(
            num_core_concepts=100,
            latent_pool_multiplier=3,
            prefer_stable_core_for_small_lexicons=True,
            initial_derivation_rate=0.06 if profile is not MorphologyProfile.ISOLATING else 0.0,
            initial_colexification_rate=0.04,
        ),
        "borrowing": BorrowingConfig(
            enabled=True,
            lognormal_mu=borrowing_mu,
            shared_turnover_coupling=0.70,
        ),
        "noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT),
        "oracle": OracleConfig(),
    }
    base_kwargs.update(overrides)
    return SimulationConfig(**base_kwargs)


def _preset_standard() -> dict[str, Any]:
    return {
        "family_id": "SYNTH_STD_001",
        "seed": 42,
        "tree": TreeConfig(num_leaves=12, root_depth_ky=4.0),
        "geography_rate": GeographyRateConfig(),
        "phonology": PhonologyConfig(),
        "prosody_tone": ProsodyToneConfig(),
        "morphology": MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=4,
            verb_paradigm_cells=5,
            export_paradigms=False,
        ),
        "lexicon": LexiconConfig(num_core_concepts=100, latent_pool_multiplier=3),
        "borrowing": BorrowingConfig(),
        "noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT),
        "oracle": OracleConfig(),
    }


def _preset_icelandic_isolate() -> dict[str, Any]:
    return {
        "family_id": "SYNTH_ISO_001",
        "seed": 101,
        "tree": TreeConfig(num_leaves=10, root_depth_ky=4.5, polytomy_probability=0.05),
        "geography_rate": GeographyRateConfig(
            island_jump_probability=0.35,
            island_jump_distance=8.5,
            beta_iso=0.95,
            sigma_clock=0.40,
            contact_bandwidth=2.2,
            basal_island_isolate=True,
        ),
        "phonology": PhonologyConfig(
            rule_rate_per_ky=3.2,
            areal_phon_coupling_strength=0.10,
            linkage_sharing_prob=0.15,
        ),
        "prosody_tone": ProsodyToneConfig(
            stress_system="initial",
            tonogenesis_probability=0.05,
            registrogenesis_probability=0.03,
            base_coda_tonogenesis_rate_per_ky=0.008,
            base_denovo_registrogenesis_rate_per_ky=0.003,
        ),
        "morphology": MorphologyConfig(
            profile=MorphologyProfile.FUSIONAL,
            noun_paradigm_cells=5,
            verb_paradigm_cells=5,
            boundary_fusion_rate_per_ky=0.45,
            analogical_leveling_rate_per_ky=0.50,
            export_paradigms=False,
        ),
        "lexicon": LexiconConfig(num_core_concepts=100, latent_pool_multiplier=3),
        "borrowing": BorrowingConfig(
            lognormal_mu=math.log(1.2),
            lognormal_sigma=1.1,
            spatial_decay_scale=2.0,
        ),
        "noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT),
        "oracle": OracleConfig(),
    }


def _preset_tonal_sinosphere() -> dict[str, Any]:
    return {
        "family_id": "SYNTH_TONE_001",
        "seed": 202,
        "tree": TreeConfig(num_leaves=12, root_depth_ky=3.5, polytomy_probability=0.10),
        "geography_rate": GeographyRateConfig(domain_radius=8.0, beta_iso=0.35),
        "phonology": PhonologyConfig(
            consonant_inventory_min=18,
            consonant_inventory_max=36,
            vowel_inventory_min=5,
            vowel_inventory_max=10,
            rule_rate_per_ky=3.4,
            erosion_compounding_threshold_segments=2.5,
        ),
        "prosody_tone": ProsodyToneConfig(
            initial_tone_mode="complex",
            initial_tonal=True,
            initial_tone_count=4,
            tonogenesis_probability=0.85,
            registrogenesis_probability=0.45,
            base_coda_tonogenesis_rate_per_ky=0.15,
            base_denovo_registrogenesis_rate_per_ky=0.045,
            base_secondary_split_rate_per_ky=0.35,
            base_tone_drift_rate_per_ky=0.35,
            max_targets_per_tbu=3,
            float_dock_direction="left",
            stress_system="none",
            tone_contour_drift_rate=0.45,
        ),
        "morphology": MorphologyConfig(
            profile=MorphologyProfile.ISOLATING,
            noun_paradigm_cells=1,
            verb_paradigm_cells=1,
            affix_innovation_rate_per_ky=0.08,
            boundary_fusion_rate_per_ky=0.40,
            analogical_leveling_rate_per_ky=0.05,
            citation_shift_rate_per_ky=0.0,
            paradigm_evolution_enabled=False,
            allow_isolating_grammaticalization=False,
            export_paradigms=False,
        ),
        "lexicon": LexiconConfig(
            num_core_concepts=100,
            latent_pool_multiplier=3,
            shift_prob_pool=0.55,
            shift_prob_compound=0.35,
            shift_prob_coinage=0.10,
        ),
        "borrowing": BorrowingConfig(lognormal_mu=math.log(2.0), lognormal_sigma=0.95),
        "noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT),
        "oracle": OracleConfig(),
    }


def _preset_fusional_paradigmatic() -> dict[str, Any]:
    return {
        "family_id": "SYNTH_FUS_001",
        "seed": 303,
        "tree": TreeConfig(num_leaves=10, root_depth_ky=4.0),
        "geography_rate": GeographyRateConfig(),
        "phonology": PhonologyConfig(
            rule_rate_per_ky=3.2,
            areal_phon_coupling_strength=0.10,
            linkage_sharing_prob=0.15,
        ),
        "prosody_tone": ProsodyToneConfig(
            stress_system="weight_sensitive",
            tonogenesis_probability=0.08,
            registrogenesis_probability=0.04,
            base_coda_tonogenesis_rate_per_ky=0.010,
            base_denovo_registrogenesis_rate_per_ky=0.004,
        ),
        "morphology": MorphologyConfig(
            profile=MorphologyProfile.FUSIONAL,
            noun_paradigm_cells=6,
            verb_paradigm_cells=6,
            num_inflectional_classes=3,
            affix_innovation_rate_per_ky=0.45,
            boundary_fusion_rate_per_ky=0.55,
            analogical_leveling_rate_per_ky=0.65,
            citation_shift_rate_per_ky=0.25,
            class_migration_rate_per_ky=0.28,
            class_contagion_strength=2.0,
            export_paradigms=True,
        ),
        "lexicon": LexiconConfig(
            num_core_concepts=100,
            latent_pool_multiplier=3,
            initial_derivation_rate=0.05,
        ),
        "borrowing": BorrowingConfig(),
        "noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT),
        "oracle": OracleConfig(compute_paradigm_comparison=True),
    }


def _preset_high_contact_sprachbund() -> dict[str, Any]:
    return {
        "family_id": "SYNTH_CONTACT_001",
        "seed": 404,
        "tree": TreeConfig(num_leaves=14, root_depth_ky=4.0, polytomy_probability=0.12),
        "geography_rate": GeographyRateConfig(
            domain_radius=4.5,
            ou_theta=0.55,
            island_jump_probability=0.0,
            island_jump_distance=0.0,
            contact_bandwidth=3.5,
            beta_iso=0.20,
        ),
        "phonology": PhonologyConfig(
            rule_rate_per_ky=3.0,
            areal_phon_coupling_strength=0.75,
        ),
        "prosody_tone": ProsodyToneConfig(
            tonogenesis_probability=0.25,
            registrogenesis_probability=0.15,
            areal_tone_coupling_strength=1.4,
        ),
        "morphology": MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=4,
            verb_paradigm_cells=4,
            export_paradigms=False,
        ),
        "lexicon": LexiconConfig(num_core_concepts=100, latent_pool_multiplier=3),
        "borrowing": BorrowingConfig(
            enabled=True,
            lognormal_mu=math.log(4.5),
            lognormal_sigma=0.85,
            spatial_decay_scale=3.5,
            external_substrate_rate_per_100_ky=1.2,
            loan_cognacy_mode=LoanCognacyMode.STRATIFIED,
            marginal_phoneme_import_prob=0.28,
            prestige_asymmetry_strength=1.10,
            wanderwort_relay_prob=0.35,
        ),
        "noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT),
        "oracle": OracleConfig(),
    }


def _preset_golden_fixture() -> dict[str, Any]:
    return {
        "family_id": "SYNTH_GOLDEN_001",
        "seed": 20260401,
        "tree": TreeConfig(num_leaves=6, root_depth_ky=3.0, polytomy_probability=0.0),
        "geography_rate": GeographyRateConfig(island_jump_probability=0.15, beta_iso=0.50),
        "phonology": PhonologyConfig(
            consonant_inventory_min=14,
            consonant_inventory_max=22,
            vowel_inventory_min=5,
            vowel_inventory_max=7,
            rule_rate_per_ky=2.8,
            leaf_stress_transcription_probability=0.0,
        ),
        "prosody_tone": ProsodyToneConfig(tonogenesis_probability=0.35),
        "morphology": MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=4,
            verb_paradigm_cells=4,
            paradigm_evolution_enabled=False,
            export_paradigms=True,
        ),
        "lexicon": LexiconConfig(num_core_concepts=40, latent_pool_multiplier=3),
        "borrowing": BorrowingConfig(loan_cognacy_mode=LoanCognacyMode.STRATIFIED),
        "noise": NoiseConfig.for_level(NoiseLevel.LIGHT_DEFAULT),
        "oracle": OracleConfig(compute_level_ii=True, compute_paradigm_comparison=True),
        "emit_workbench_payload": True,
    }


_PRESET_BUILDERS = {
    PresetName.STANDARD: _preset_standard,
    PresetName.ICELANDIC_ISOLATE: _preset_icelandic_isolate,
    PresetName.TONAL_SINOSPHERE: _preset_tonal_sinosphere,
    PresetName.FUSIONAL_PARADIGMATIC: _preset_fusional_paradigmatic,
    PresetName.HIGH_CONTACT_SPRACHBUND: _preset_high_contact_sprachbund,
    PresetName.GOLDEN_FIXTURE: _preset_golden_fixture,
}


__all__ = [
    "BorrowingConfig",
    "GeographyRateConfig",
    "LexiconConfig",
    "MorphologyConfig",
    "NoiseConfig",
    "OracleConfig",
    "PhonologyConfig",
    "ProsodyToneConfig",
    "SimulationConfig",
    "TreeConfig",
    "sample_open_simulation_config",
]
