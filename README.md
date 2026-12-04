# conlang_cognate_generation

A standalone, de-contaminated **root-to-tip synthetic phylogenetic data generator** for historical linguistics and computational phylogenetics.

## Overview

`conlang_cognate_generation` simulates linguistic evolution from a proto-language root down a phylogenetic tree to leaf languages, producing unbiased benchmarks and training data free from pretraining memorization:

- **Tree & branch-length evolution:** Simulates phylogenetic trees with branch-length-scaled chronological sound changes (feeding, bleeding, chain shifts) and opaque language, node, and concept IDs.
- **Typologically grounded priors:** Samples phoneme inventories, phonotactics, and conditioned sound changes from empirical diachronic priors (Index Diachronica and held-out Lexibank data).
- **Prosody, morphology & contact:** Models syllable/prosodic tiers (including tonogenesis), morphological innovations and boundary fusion, empirically grounded lexical replacement, and contemporaneous horizontal borrowing.
- **Standardized interchange & oracle:** Exports standard CLDF Wordlists alongside versioned ground-truth proto-lexicons for all internal nodes, derivation traces, and an exact identifiability oracle.

Designed as an independent, installable package consumable by [`cognate-reconstruction`](https://github.com/acraevschi/cognate-reconstruction) and other historical linguistics tools.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
