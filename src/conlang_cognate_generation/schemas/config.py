"""Frozen Pydantic v2 simulation configuration and typological presets."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from conlang_cognate_generation.schemas.common import (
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
    SynthPhyloModel,
    UnitFloat,
    validate_safe_identifier,
)


class TreeConfig(SynthPhyloModel):
    """Time-calibrated phylogeny and polytomy parameters."""

    num_leaves: int = Field(default=12, ge=3, le=200)
    root_depth_ky: float = Field(default=4.0, gt=0.1, le=20.0)
    birth_rate: PosFloat = Field(default=0.8)
    death_rate: NonNegFloat = Field(default=0.2)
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
    mean_preserving_rate_norm: bool = True
    expose_geography_in_truth: bool = True


class PhonologyConfig(SynthPhyloModel):
    """Root inventory bounds, per-family rule-family Dirichlet, and Wedel homeostasis."""

    consonant_inventory_min: int = Field(default=14, ge=6, le=80)
    consonant_inventory_max: int = Field(default=32, ge=8, le=100)
    vowel_inventory_min: int = Field(default=4, ge=3, le=30)
    vowel_inventory_max: int = Field(default=10, ge=3, le=35)
    rule_rate_per_ky: float = Field(default=3.0, ge=0.0, le=30.0)
    dirichlet_concentration: PosFloat = Field(default=1.5)
    rule_family_alpha: dict[RuleFamily, PosFloat] | None = None
    wedel_functional_load_strength: float = Field(default=0.65, ge=0.0, le=5.0)
    homeostasis_min_consonants: int = Field(default=10, ge=5)
    homeostasis_min_vowels: int = Field(default=3, ge=2)
    homeostasis_max_inventory: int = Field(default=65, ge=15)
    chain_shift_probability: UnitFloat = Field(default=0.22)
    erosion_compounding_threshold_segments: float = Field(default=2.8, ge=1.5)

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
    """Stress, 3-stage tonogenesis/registrogenesis, and autosegmental tone docking."""

    initial_tonal: bool = False
    initial_tone_count: int = Field(default=0, ge=0, le=8)
    tonogenesis_probability: UnitFloat = Field(default=0.20)
    registrogenesis_probability: UnitFloat = Field(default=0.15)
    max_targets_per_tbu: int = Field(default=3, ge=1, le=3)
    float_dock_direction: Literal["left", "right"] = "left"
    stress_system: Literal["initial", "penultimate", "final", "weight_sensitive", "none"] = "penultimate"
    tone_contour_drift_rate: NonNegFloat = Field(default=0.25)

    @model_validator(mode="after")
    def _validate_initial_tone(self) -> ProsodyToneConfig:
        if self.initial_tonal and self.initial_tone_count < 2:
            raise ValueError("initial_tonal=True requires initial_tone_count >= 2")
        if not self.initial_tonal and self.initial_tone_count != 0:
            raise ValueError("initial_tonal=False requires initial_tone_count == 0")
        if self.max_targets_per_tbu == 1 and self.initial_tone_count > 5:
            raise ValueError(
                "max_targets_per_tbu=1 supports at most 5 distinct single-digit Chao level tones "
                f"(initial_tone_count={self.initial_tone_count} > 5)"
            )
        return self


class MorphologyConfig(SynthPhyloModel):
    """4–6-cell noun/verb inflectional paradigms, fusion, leveling, and citation shifts."""

    profile: MorphologyProfile = MorphologyProfile.AGGLUTINATIVE
    noun_paradigm_cells: int = Field(default=4, ge=1, le=6)
    verb_paradigm_cells: int = Field(default=5, ge=1, le=6)
    affix_innovation_rate_per_ky: NonNegFloat = Field(default=0.35)
    boundary_fusion_rate_per_ky: NonNegFloat = Field(default=0.30)
    analogical_leveling_rate_per_ky: NonNegFloat = Field(default=0.40)
    citation_shift_rate_per_ky: NonNegFloat = Field(default=0.12)
    reduplication_rate_per_ky: NonNegFloat = Field(default=0.08)
    export_paradigms: bool = False

    @model_validator(mode="after")
    def _validate_profile_cells(self) -> MorphologyConfig:
        if self.profile is MorphologyProfile.ISOLATING:
            if self.noun_paradigm_cells != 1 or self.verb_paradigm_cells != 1:
                raise ValueError(
                    "MorphologyProfile.ISOLATING requires noun_paradigm_cells=1 and verb_paradigm_cells=1"
                )
        else:
            if not (4 <= self.noun_paradigm_cells <= 6):
                raise ValueError(
                    f"{self.profile.value} profile requires noun_paradigm_cells in 4..6, "
                    f"got {self.noun_paradigm_cells}"
                )
            if not (4 <= self.verb_paradigm_cells <= 6):
                raise ValueError(
                    f"{self.profile.value} profile requires verb_paradigm_cells in 4..6, "
                    f"got {self.verb_paradigm_cells}"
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
    debug_glosses: bool = False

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
    nativize_segments: bool = True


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
        """Construct a validated ``SimulationConfig`` from one of the 6 built-in presets."""
        preset_enum = preset if isinstance(preset, PresetName) else PresetName(preset)
        base_kwargs: dict[str, Any] = _PRESET_BUILDERS[preset_enum]()
        base_kwargs["preset"] = preset_enum
        if family_id is not None:
            base_kwargs["family_id"] = family_id
        if seed is not None:
            base_kwargs["seed"] = seed
        base_kwargs.update(overrides)
        return cls(**base_kwargs)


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
        ),
        "phonology": PhonologyConfig(rule_rate_per_ky=3.2),
        "prosody_tone": ProsodyToneConfig(stress_system="initial", tonogenesis_probability=0.05),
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
            initial_tonal=False,
            initial_tone_count=0,
            tonogenesis_probability=0.85,
            registrogenesis_probability=0.45,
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
        "phonology": PhonologyConfig(rule_rate_per_ky=3.2),
        "prosody_tone": ProsodyToneConfig(stress_system="weight_sensitive", tonogenesis_probability=0.08),
        "morphology": MorphologyConfig(
            profile=MorphologyProfile.FUSIONAL,
            noun_paradigm_cells=6,
            verb_paradigm_cells=6,
            affix_innovation_rate_per_ky=0.45,
            boundary_fusion_rate_per_ky=0.55,
            analogical_leveling_rate_per_ky=0.65,
            citation_shift_rate_per_ky=0.25,
            export_paradigms=True,
        ),
        "lexicon": LexiconConfig(num_core_concepts=100, latent_pool_multiplier=3),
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
        "phonology": PhonologyConfig(rule_rate_per_ky=3.0),
        "prosody_tone": ProsodyToneConfig(tonogenesis_probability=0.30),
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
        ),
        "prosody_tone": ProsodyToneConfig(tonogenesis_probability=0.35),
        "morphology": MorphologyConfig(
            profile=MorphologyProfile.AGGLUTINATIVE,
            noun_paradigm_cells=4,
            verb_paradigm_cells=4,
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
]
