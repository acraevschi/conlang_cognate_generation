# SynthPhylo (`conlang_cognate_generation`)

**SynthPhylo** (`conlang_cognate_generation`) is a standalone, de-contaminated **root-to-tip synthetic phylogenetic data generator** for historical linguistics, comparative reconstruction, and computational phylogenetics.

It simulates realistic diachronic evolution from a proto-language root down a time-calibrated phylogenetic tree to observed leaf languages, exporting standard **CLDF Wordlists** paired with versioned ground-truth proto-lexicons at every internal node, complete slot-level derivation traces, phonological class registries, and a formal **3-level Identifiability Oracle**.

Because generated families use freshly sampled proto-lexicons, opaque identifiers (`L01`.., `N00`.., `CONCEPT_001`..), and empirical priors compiled from full cross-linguistic typological databases (with optional `--holdout-clades` / `--holdout-datasets` filtering for real-language benchmark training), SynthPhylo provides zero-memorization benchmarks and training corpora for automated historical reconstruction systems such as [`cognate-reconstruction`](https://github.com/acraevschi/cognate-reconstruction).

---

## Key Capabilities & Architecture

SynthPhylo is engineered as a modular, deterministic, zero-`lingpy` / zero-downstream-dependency Python 3.11+ package:

1. **Common Random Numbers (`rng.py`)**: SHA-256-keyed `SeedHierarchy` splits independent PRNG streams across canonical subsystems (`tree`, `geography`, `priors`, `proto_lexicon`, `phonology`, `sound_change`, `prosody`, `morphology`, `lexical_replacement`, `borrowing`, `noise`, `oracle`) so toggling `noise.level` leaves all upstream Track A vertical evolution 100% bit-for-bit invariant, and toggling `borrowing.enabled` leaves Track A 100% invariant whenever `areal_tone_coupling_strength == 0` and `shared_turnover_coupling == 0`.
2. **Time-Calibrated Phylogeny & Internal 2D Geography (`tree/`)**:
   - Exact Stadler (2011) / Yang & Rannala (1997) conditioned birth-death trees with controlled hard polytomies and optional outgroups.
   - Bounded 2D Ornstein–Uhlenbeck habitat trajectories, speciation-time island/barrier founder jumps, scale-invariant isolation scores, bounded OU sociolinguistic prestige trajectories (`prestige_score`, `prestige_asymmetry_strength`), and shifted correlated bivariate lognormal phonological & lexical clocks.
3. **Orthogonal Annotation-Graph Word State (`schemas/word_state.py`)**:
   - Linear BIPA skeletal slots (`SegSlot`), first-class morphological boundaries (`+` compound, `-` affix), morpheme ownership (`Morph`), autosegmental tones (`ToneAuto`) realizing standalone superscript Chao pitch tokens (`⁵⁵`, `²¹⁴`, `³³`), and deterministic derived syllables (`DerivedSyllable`).
   - Exact slot- and tone-level vertical provenance via typed `DerivationEdge` tags (`COPY`, `SUB`, `DEL`, `INS`, `COAL`, `SPLIT`, `META`, `TRANSPHON`, `COMP_LEN`, `REDOCK`, `FUSION`, `AFFIX`, `COMPOUND`, `REDUP`, `ANALOGY`, `CITATION_SHIFT`, `SEM_SHIFT`, `LOAN`, `NOISE`).
4. **8-Family Feature-Algebraic Phonology, Prosody & Contact Diffusion (`phonology/`)**:
   - Compositional BIPA feature algebra over canonical NFC segments and 32 standard natural classes (`$FRONT_VOWEL`, `$VOICELESS_STOP`, `$VOWEL`, etc.).
   - Per-family Dirichlet-Multinomial rule propensities calibrated to exposure-normalized *Index Diachronica* transitions, Martinet push-chain ordering, Wedel et al. (2013) functional-load merger damping, and PHOIBLE inventory homeostasis.
   - Branch-evolving `SyllabificationGrammar` (`max_onset`, `max_coda` drift) and standalone diachronic stress shifts (`prosody_shift`), plus 3-stage Haudricourt–Thurgood–Gedney coda-loss tonogenesis, onset-voicing registrogenesis, contour drift/tone-box mergers, and Goldsmith floating-tone `REDOCK` on vowel deletion.
   - *Sprachbund* areal sound-change diffusion (`areal_phon_coupling_strength`, `areal_source_branch_id`) and post-split dialect-continuum wave-model linkage (`linkage_window_ky`, `linkage_origin_branch_id`).
5. **Inflectional Classes, Morphology & Co-Evolving Lexicon (`morphology/`, `lexicon/`)**:
   - `ISOLATING` (1-cell), `AGGLUTINATIVE` (4–6-cell), and `FUSIONAL` (4–6-cell with metaphony & early fusion) inflectional paradigms across 1–3 inflectional classes (`cls_major`, `cls_minor`, `cls_archaic`), with class-contagion leveling, inter-class productive migration, lexical-source grammaticalization of clade affixes (`grammaticalization_probability`), Romance-style citation-cell shifts, reduplication, and `+`/`-` boundary fusion.
   - `N_core` core concepts co-evolving alongside a `3×` latent semantic-shift pool (`POOL_*`), CLICS³ `t=0` colexification/derivation networks and diachronic core-to-core shifts (`core_colex_shift`), erosion-boosted compounding, and calibrated synonymy.
   - Contemporaneous `ContacTrees` horizontal borrowing with prestige asymmetry, phonotactic loanword syllable repair (`epenthesis`/`deletion`), prestige-gated marginal loan phonemes (promoting to core on threshold attestation), multi-hop *Wanderwörter* cascades, and 4 cognacy policies (`stratified`, `always_lumped`, `always_separate`, `flagged_doubt`).
   - Calibrated fieldwork micro-noise (`sterile` 0%, `light_default` 2.5%, `fieldwork_noisy` 8.0%) via Miller–Nicely perceptual confusions and Chao tone slips.
6. **Multi-Level Identifiability Oracle (`oracle/`)** & **Standardized Export (`export/`)**:
   - Exact `pycldf`-validated CLDF Wordlists, versioned JSON sidecars + JSON Schemas, optional zero-dependency `WorkbenchPayload` JSON adapter, and programmatic `validate_bundle`.

---

## Installation

```bash
# Editable install in your Python 3.11+ environment
pip install -e ".[dev]"

# Or within a dedicated conda environment
conda run -n llm_reconstruction pip install -e ".[dev]"
```

Run tests:

```bash
conda run -n llm_reconstruction python -m pytest -v
```

---

## CLI Usage (`synthphylo`)

Installing the package exposes the `synthphylo` console script (also runnable via `python -m conlang_cognate_generation.cli`).

### 1. Generate a Synthetic Language Family

```bash
# Default open dynamic-typology mode (12 leaves, 100 concepts, continuous empirical draws)
synthphylo generate \
  --output-dir ./out \
  --family-id SYNTH_OPEN_001 \
  --seed 42 \
  --preset open \
  --emit-workbench-payload

# Named preset bookmark (standard: 12 leaves, 100 concepts, light_default noise, stratified loans)
synthphylo generate \
  --output-dir ./out \
  --family-id SYNTH_DEMO_001 \
  --seed 42 \
  --preset standard \
  --emit-workbench-payload

# Tonal Sinosphere preset with custom size & sterile noise
synthphylo generate \
  --output-dir ./out \
  --preset tonal_sinosphere \
  --num-leaves 8 \
  --num-concepts 40 \
  --noise-level sterile \
  --loan-cognacy-mode stratified \
  --emit-workbench-payload

# Fusional paradigmatic family with exported paradigms.csv and custom YAML/JSON config
synthphylo generate \
  --output-dir ./out \
  --config my_family_config.yaml \
  --export-paradigms \
  --emit-workbench-payload
```

Key `generate` flags:
- `--output-dir <dir>`: Parent directory; bundle is written to `<output-dir>/<family_id>`.
- `--family-id <id>`, `--seed <int>`, `--preset <name>` (default: `open`), `--config <json_or_yaml>`
- `--num-leaves <int>`, `--num-concepts <int>`
- `--export-paradigms` / `--no-export-paradigms`
- `--emit-workbench-payload` / `--no-emit-workbench-payload`
- `--loan-cognacy-mode stratified|always_lumped|always_separate|flagged_doubt`
- `--noise-level sterile|light_default|fieldwork_noisy`
- `--debug-glosses`, `--expose-loans-in-cldf`, `--include-config-snapshot` (all `False` by default in blind mode)

### 2. Export the Deterministic 18-Concept Golden Fixture

```bash
synthphylo golden-fixture \
  --output-dir ./out \
  --family-id SYNTH_GOLDEN_001 \
  --emit-workbench-payload \
  --export-paradigms
```

### 3. Validate an Exported Bundle

```bash
synthphylo validate-bundle ./out/SYNTH_GOLDEN_001 --strict-warnings --json
```

Verifies `pycldf.Dataset.validate()`, blind-geography/blind-concepticon hygiene, NFC & BIPA token cleanliness, disjoint complete tone-inclusive `Segment_Slice` coverage, `dataset_sha256` integrity, all `truth/*.json` / `phoneme_classes.json` / `identifiability_oracle.json` Pydantic schemas, and `workbench/` anti-leakage checks.

### 4. Verify (or Rebuild) Bundled Empirical Priors

```bash
# Default verification: checks SHA-256 digests and 0 holdout leaks
synthphylo build-priors --verify-only

# Developer rebuild from local raw/extracted source caches (default: full cross-linguistic coverage, 0 holdouts)
synthphylo build-priors --rebuild --raw-cache-dir .cache/raw_priors

# Optional: rebuild excluding specific real-language clades / datasets for real-family evaluation
synthphylo build-priors --rebuild --holdout-clades Indo-European,Romance,Polynesian,Burmish,Lolo-Burmese --holdout-datasets walworthpolynesian,hillburmish,iecor,meloniromance,saenkoromance
```

### 5. Export Versioned JSON Schemas

```bash
synthphylo export-schemas --output-dir ./schemas
```

### 6. Interactive Language-Family Inspector (`synthphylo inspect`)

Build a self-contained desktop- and mobile/touch-ready interactive HTML explorer (zero `matplotlib`/`PIL` dependencies) to inspect one or more exported SynthPhylo bundles family-by-family — featuring a fluid `1920px` layout, responsive `Stacked | Cladogram | 2D Map` subtabs, **Presentation View**, side-by-side **Split** / **Expand Map** view, **Fit Clade** auto-zoom & **Full World (R=10)** toggles with pinch/wheel zoom, pan, and 2D collision-free node labels, open-fork cladogram labels with inherited island markers and directional borrowing arrows, unified color-coded morpheme chips with inline Chao tones, target-isolated textbook derivation traces (with optional **Show technical IDs**), v0.4 provenance pills/badges (`PROSODY_SHIFT`, `Sprachbund ← ...`, `Linkage ↔ ...`, `Wanderwort`, `Marginal`, `Syllables`, `Prestige`, paradigm `cls_major`/`cls_minor`/`cls_archaic`, and `CELL_GAIN`/`CELL_LOSS`/`CLASS_SPLIT`), inflectional paradigm matrices, and the 3-level Identifiability Oracle:

```bash
synthphylo inspect \
  ./out/SYNTH_GOLDEN_001 ./out/SYNTH_OPEN_001 \
  --output ./out/family_inspector.html \
  --export-json ./out/family_inspector.json \
  --walkthrough-href ./index.html \
  --title "SynthPhylo Family Explorer"
```

Pass `--antigravity-ui` when generating an HTML artifact for Antigravity's native themed side pane, or `--walkthrough-href <url>` to render a top breadcrumb back to the visual walkthrough hub. You can also load any `--export-json` file directly inside the HTML explorer via the **Load JSON** button.

### 7. Interactive Visual Walkthrough Hub (`synthphylo walkthrough`)

Build the unified 2-part mobile- and desktop-ready visual walkthrough (**Part I:** Unsupervised comparative reconstruction via a tool-augmented LLM harness; **Part II:** De-contaminated root-to-tip language-family simulation in `SynthPhylo v0.4`), complete with interactive inline micro-sandboxes, a zero-dependency scannable projector QR code modal, and a direct bridge to the Family Inspector:

```bash
synthphylo walkthrough \
  --output ./out/index.html \
  --inspector-href inspector.html \
  --public-url https://acraevschi.github.io/conlang_cognate_generation/
```

Pass `--no-inspector-link` / `--antigravity-ui` for standalone single-file embeds, or `--default-part part-2` to open directly on the `SynthPhylo v0.4` pipeline walkthrough.

---

## Python API Quickstart

```python
from conlang_cognate_generation import (
    SimulationConfig,
    export_simulation_bundle,
    simulate_family,
    validate_bundle,
    write_golden_fixture,
)

# 1. Full simulation from a typological preset
cfg = SimulationConfig.from_preset(
    "fusional_paradigmatic",
    family_id="SYNTH_FUS_DEMO",
    seed=303,
    emit_workbench_payload=True,
)
bundle = simulate_family(cfg)
exported = export_simulation_bundle(bundle, "./out")
assert exported.validation_report.ok

# 2. Deterministic 18-concept golden fixture (<1 s)
golden_res = write_golden_fixture("./out", family_id="SYNTH_GOLDEN_001")
report = validate_bundle(golden_res.bundle_root)
assert report.ok
```

---

## Exported Bundle Directory Layout

Every generated family is written to `<output-dir>/<family_id>/`:

```text
<output-dir>/<family_id>/
├── generation_manifest.json          # Blind-safe provenance manifest (synthphylo-manifest-v1)
├── phoneme_classes.json              # Family-wide unscoped $CLASS_ID registry (phoneme-classes-v1)
├── identifiability_oracle.json       # Multi-level identifiability report (identifiability-oracle-v1)
├── tree.nwk                          # Bare rooted Newick with explicit internal node IDs
├── tree_dataset_scoped.nwk           # Dataset-prefixed Newick ('<family_id>:N00', '<family_id>:L01', ...)
├── cldf/                             # Blind-safe pycldf-validated CLDF Wordlist
│   ├── Wordlist-metadata.json        # Strictly single metadata JSON; Segment_Slice propertyUrl set
│   ├── languages.csv                 # Opaque leaf IDs; NO Latitude/Longitude/Glottocode/Macroarea
│   ├── parameters.csv                # Opaque CONCEPT_001.. IDs; NO Concepticon_ID in blind mode
│   ├── forms.csv                     # Opaque F_<lang>_<concept>_<idx> IDs, NFC Form, Segments (+/-/Chao tones), Loan=False
│   ├── cognates.csv                  # Opaque COG_NNNN Cognateset_IDs, disjoint tone-inclusive 1-based Segment_Slice + Doubt
│   ├── trees.csv                     # Calendar Newick tree in blind mode (clock-scaled T02 only in non-blind mode)
│   └── paradigms.csv                 # Optional observed leaf inflectional paradigms
├── truth/                            # Evaluation-only ground truth (never read by blind solvers)
│   ├── proto_lexicons.json           # Internal-node proto-forms, morpheme slices, validity_by_view, geography
│   ├── branch_rules.json             # Chronological sound changes + $CLASS_ID DSL projections
│   ├── events.json                   # Complete event ledger (rules, morphology, shifts, loans, noise)
│   ├── derivation_traces.json        # Slot- and tone-level vertical DerivationEdge DAG
│   └── paradigms.json                # Full internal + leaf inflectional paradigms
├── schemas/                          # Deterministic JSON Schemas (*.schema.json)
└── workbench/                        # Optional zero-dependency downstream payload
    └── <family_id>.payload.json      # Strict WorkbenchPayload with split :underdetermined bindings
```

---

## Typological Presets & Curated Golden Fixture

| Preset | Leaves | Depth (ky) | Morphology | Prosody / Tone | Contact / Geography |
|---|---:|---:|---|---|---|
| `open` *(default)* | 12 | 4.0 | Open draw (`22%` iso / `48%` agg / `30%` fus, 1–3 classes) | WALS 12A syllable + 13A tone prior, stress/syllable drift & CTMC | Continuous 2D radius, prestige drift, *Sprachbund* & linkage diffusion |
| `standard` | 12 | 4.0 | Agglutinative (4N/5V) | Penultimate stress, unified CTMC | Moderate contact, `light_default` noise |
| `icelandic_isolate` | 10 | 4.5 | Fusional (5N/5V) | Initial stress | High island-jump rate, low areal/linkage coupling & isolation damping |
| `tonal_sinosphere` | 12 | 3.5 | Isolating (1N/1V) | Stressless, boosted coda tonogenesis & register splits, contour drift | Moderate contact, high compounding |
| `fusional_paradigmatic` | 10 | 4.0 | Fusional (6N/6V, 3 classes, exported) | Weight-sensitive stress | High fusion, class-contagion leveling, migration & citation-cell shift |
| `high_contact_sprachbund` | 14 | 4.0 | Agglutinative (4N/4V) | Penultimate stress, high areal tone & rule coupling | Compact habitat, zero island barriers, *Wanderwörter* & marginal loans |
| `golden_fixture` | 6 (4 in curated) | 3.0 (2.5) | Agglutinative (4N/4V, exported) | Coda-loss tonogenesis | `STRATIFIED` loans, `WorkbenchPayload` enabled |

### Curated 18-Concept Golden Fixture (`SYNTH_GOLDEN_001`)

`write_golden_fixture` / `synthphylo golden-fixture` builds a fast (`<1 s`), 100% deterministic **3-internal-node (`N00`, `N01`, `N02`), 4-leaf (`L01`–`L04`), 18-concept** miniature family exercising all 9 key diachronic and identifiability edge cases in one inspectable bundle:
1. Conditioned split (`*k > tʃ / _ $FRONT_VOWEL`) with valid `$CLASS_ID` projection (`CONCEPT_001`–`CONCEPT_003`).
2. Haudricourt coda-loss tonogenesis (`*paʔ > pa⁵⁵`, `*pah > pa²¹`, `*pa > pa³³` on `N01->L01`/`N01->L02`, `CONCEPT_004`–`CONCEPT_006`) demonstrating tone-inclusive `Segment_Slice`s and `RAW_TOKENS` (`VALIDATED`) vs. `SEGMENTAL_ONLY` (`UNDERDETERMINED`) divergence at `N01`.
3. Binary-root peripheral `-`-bounded suffixation cladistic ties (`N01` `-ni` vs. `N02` `-ru`, `CONCEPT_007`–`CONCEPT_008`).
4. Compound `+ > Ø` boundary fusion feeding intervocalic lenition (`*ka+pata -> *kapata -> kabada`, `CONCEPT_009`) while preserving 2 disjoint morpheme slices.
5. 4-cell paradigms demonstrating Sturtevant's Paradox final devoicing (`*rad > rat` vs. `*rad-a > rad-a`, `CONCEPT_010`, `paradigm_resolves_ambiguity == True`), Kuryłowicz/Mańczak analogical leveling on a low-stability stem (`CONCEPT_011`) while high-stability `CONCEPT_010` resists, and Romance-style citation-cell shift (`CONCEPT_012`).
6. Contemporaneous `L02`/`L03` borrowing contrasting an early pre-shift cryptic loan (`CONCEPT_013`, `STRATIFIED` lumped) vs. a late post-shift transparent loan (`CONCEPT_014`, `STRATIFIED` separated).
7. Co-evolving `3×` latent-pool semantic replacement (`POOL_0001 -> CONCEPT_015`) plus parallel semantic-shift homoplasy (`POOL_0002 -> CONCEPT_016` independently on `L01` and `L03`, `parallel_semantic_shift_homoplasy == True`).
8. Pan-clade merger (`*q, *k > k` counterfeeding palatalization, `CONCEPT_017`) yielding `PAN_CLADE_MERGER`, `TargetValidity.UNDERDETERMINED` with `tie_alternatives`, and a split `:underdetermined` `HistoricalFormBinding` in `workbench/`.
9. `light_default` leaf transcription micro-noise (`EdgeTag.NOISE`, `CONCEPT_018` on `L04`).

---

## 3-Level Identifiability Oracle

Because neutralizations (pan-clade mergers, pan-clade deletions, lost split triggers, lexical etymon ties) make certain proto-forms mathematically non-identifiable from observed leaves, SynthPhylo computes an exact **3-level Identifiability Oracle** (`identifiability_oracle.json`) across **3 regimes** (`blind_observed__subtree_only`, `blind_observed__with_outgroups`, `oracle_cognacy`) × **3 representation views** (`raw_tokens`, `segmental_only`, `boundary_stripped_relabel`):

- **Level 0 (Onomasiological Lexical Assessment):** Computes child-clade etymon parsimony ties (`etymon_identifiable`, `num_competing_etymons`, `etymon_tie_probability`, `cognate_leaf_fraction`) and detects independent parallel shifts of the same latent-pool etymon (`parallel_semantic_shift_homoplasy`).
- **Level I (Open-Inventory Counterfactual Replay):** Conditional on the true regular branch cascades along descendant cognate paths, evaluates open-inventory counterfactual substitutions over $\Sigma_{\text{cand}}(u) = \Sigma_u \cup \bigcup_\ell \Sigma_\ell$ (including joint substitutions over zero-reflex slots) and ledger-projected conditioning separability. Classifies each `(node_id, concept_id, regime, view)` as `validated_target` vs. `underdetermined` with up to $K_{\max}$ distinct `tie_alternatives`, plus `consistent_tie_upper_bound` and `bayes_tie_expectation`.
- **Level II (Reference Reconstructor Ceilings & Ablations):** Zero-`lingpy` DP BIPA feature-weighted alignment, unit-cost Sankoff parsimony, Leave-One-Word-Out (LOO) empirical CTMC Felsenstein pruning posterior, Hoenigswald split-free regularity score, *Index Diachronica*-weighted directional naturalness score, B-Cubed F1, outcome-based noise & loan ablation $\Delta\text{NED}$, exact binomial tie calibration $p$-value, and `ParadigmRecoverabilityComparison` (`citation_only` vs. `with_paradigms`).

---

## Blind-Evaluation & Anti-Contamination Guarantees

1. **Zero Ground-Truth Leakage in Blind Files**:
   - `cldf/languages.csv` omits `Latitude` and `Longitude` (Lyle Campbell blind-geography rule) and leaves `Glottocode` and `Macroarea` blank.
   - `cldf/parameters.csv` uses opaque `CONCEPT_001`.. labels and omits `Concepticon_ID` in blind mode.
   - `cldf/forms.csv` anonymizes leaf IDs to opaque `F_<lang>_<concept>_<idx>`, sets `Loan=False` unless `--expose-loans-in-cldf` is explicitly enabled, and omits inline `Cognateset_ID` (keeping partial-cognate slices exclusively in `cognates.csv`).
   - `cldf/cognates.csv`, `cldf/paradigms.csv`, and `workbench/<family_id>.payload.json` deterministically remap all `Cognateset_ID` / `Etymon_ID` values to SHA-256-ordered opaque `COG_0001`.. IDs in blind mode (storing the opaque↔truth reverse maps exclusively in `truth/proto_lexicons.json`), and `cldf/trees.csv` omits clock-scaled `T02` in blind mode.
   - `generation_manifest.json` never records latent simulation parameters (loan counts, noise rates, coordinates, tonogenesis events, or clock asymmetries) unless `--include-config-snapshot` is explicitly requested (which sets `blind_mode=False`).
2. **Full Cross-Linguistic Empirical Priors & Optional Holdout Isolation**:
   - Default bundled empirical prior tables are compiled over the full cross-linguistic databases (`held_out_datasets: []`, `held_out_diachronica_clades: []`) because all downstream SynthPhylo evaluation is strictly on synthetic families, while always excluding the duplicate `META_APPENDIX` from *Index Diachronica* and keeping all loan/doubt/malformed-token hygiene filters active.
   - Users training models for evaluation on real-language families can pass `--holdout-clades` and `--holdout-datasets` to `synthphylo build-priors --rebuild` (or `--preset-holdouts benchmark-v1` to the extraction/compilation scripts).
   - Verified programmatically on every `synthphylo build-priors --verify-only` run and recorded with SHA-256 digests in `generation_manifest.json`.

---

## Downstream `cognate-reconstruction` Consumption

Exported bundles are directly consumable by `cognate-reconstruction` with zero manual adaptation:

```python
from pathlib import Path
from cognate_reconstruction.ingestion.cldf import load_cldf_dataset
from cognate_reconstruction.ingestion.service import ingest_payload
from cognate_reconstruction.rules.parser import parse_rule
from cognate_reconstruction.schemas.ingestion import WorkbenchPayload
from cognate_reconstruction.schemas.phoneme_classes import (
    PhonemeClassRegistry,
    load_phoneme_classes_file,
)

bundle_root = Path("./out/SYNTH_GOLDEN_001")

# 1. Load directly via CLDF Wordlist
cldf_dataset = load_cldf_dataset(bundle_root)

# 2. Or ingest the pre-built strict WorkbenchPayload (with split :underdetermined bindings)
payload = WorkbenchPayload.model_validate_json(
    (bundle_root / "workbench" / "SYNTH_GOLDEN_001.payload.json").read_text(encoding="utf-8")
)
ingested = ingest_payload(payload)

# 3. Load family-wide unscoped $CLASS_ID definitions and parse branch rules
pc_spec = load_phoneme_classes_file(bundle_root / "phoneme_classes.json")
registry = PhonemeClassRegistry(pc_spec.resolved_classes(), node_id="SYNTH_GOLDEN_001:N00")
parsed_rule = parse_rule(
    "k > tʃ / _ $FRONT_VOWEL",
    phoneme_classes=registry.as_parser_map(),
    phoneme_class_mode="file",
)
```

---

## Dual Licensing & Data Attributions

This repository uses a **dual licensing** model separating source code from pre-compiled empirical prior tables:

- **Source Code (`Apache-2.0`)**: All Python source code, schemas, CLI, tests, and scripts are licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
- **Bundled Empirical Prior Tables (`CC BY-NC-SA 4.0`)**: The pre-compiled empirical statistical tables in `src/conlang_cognate_generation/data/priors/*.json` are distributed under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)** for research and non-commercial use — see [src/conlang_cognate_generation/data/priors/LICENSE-DATA](src/conlang_cognate_generation/data/priors/LICENSE-DATA).

### Empirical Prior Sources & Attributions

1. **Index Diachronica** — Original compilation by Pogostick Man; structured LaTeX/CSV edition by `chridd` (`index-diachronica.tex`, `diachronica-data-1.csv`). Upstream license: CC BY-NC-SA 3.0 (derivative compilation distributed under CC BY-NC-SA 4.0 via later-version compatibility clause). Used for exposure-normalized diachronic transitions, conditioning templates, cascade ordering, and Dirichlet rule-family dispersion priors (full cross-linguistic coverage with non-family `META_APPENDIX` excluded; optional `--holdout-clades` supported).
2. **BDPROTO** — Marsico, E., Flavier, S., Verkerk, A., & Moran, S. (*Ancient and Reconstructed Phonological Inventories*). License: CC BY-SA 4.0. Used for proto-inventory sizes and structural series prevalence.
3. **PHOIBLE 2.0** — Moran, S., & McCloy, D. (eds.). License: CC BY-SA 3.0. Used for synchronic phoneme dispersion and inventory homeostasis bounds.
4. **CLTS** — List, J.-M., Anderson, C., Tresoldi, T., Rzymski, C., Greenhill, S., & Forkel, R. (*Cross-Linguistic Transcription Systems*). License: CC BY 4.0. Used for BIPA phoneme and Chao tone transcriptional normalization standards.
5. **Lexibank** — List, J.-M., Forkel, R., Greenhill, S. J., Rzymski, C., Englisch, J., & Gray, R. D. (*CLLD Cross-Linguistic Wordlists*). License: CC BY 4.0. Used for phonotactic CV templates, word/morpheme length distributions, synonymy rates, and branch-depth calibration (loan/doubt/malformed forms filtered).
6. **WOLD** — Haspelmath, M., & Tadmor, U. (eds.) (*World Loanword Database*). License: CC BY 4.0. Used for concept-level borrowability and lexical age profiles across all 41 WOLD languages by default (optional clade holdouts supported).
7. **Concepticon** — List, J.-M., Tjuka, A., Blum, F., Kučerová, A., Barrientos Ugarte, C., Rzymski, C., Greenhill, S. J., & Forkel, R. License: CC BY 4.0. Used for Concepticon concept identifiers linking WOLD, Lexibank cognacy turnover, and CLICS³ semantic clusters.
8. **CLICS³** — Rzymski, C., Tresoldi, T., Greenhill, S. J., et al. (*Database of Cross-Linguistic Colexifications*). License: CC BY 4.0. Used for colexification-guided semantic-shift affinity weights in the `3×` latent replacement pool (full cross-linguistic graph by default; optional clade holdouts supported).
9. **tono_db** — Cross-Linguistic Tonogenesis Database (`bambooforest/tono_db`). License: CC BY 4.0. Used for empirical tonogenesis and registrogenesis trigger-to-contour priors (full cross-linguistic coverage by default; optional clade holdouts supported).
