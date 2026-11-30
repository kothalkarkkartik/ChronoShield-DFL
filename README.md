# ChronoShield-DFL

[![DOI](https://img.shields.io/badge/DOI-10.13140%2FRG.2.2.21993.12649-00CCBB?style=flat-square)](https://doi.org/10.13140/RG.2.2.21993.12649)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg?style=flat-square)](https://creativecommons.org/licenses/by/4.0/)
[![Author](https://img.shields.io/badge/Author-Kartik%20Kothalkar-1E242B?style=flat-square)](https://github.com/kothalkarkkartik)

Official simulation and benchmark suite for:
> **ChronoShield-DFL: Spectral-Temporal Disentanglement for Byzantine-Resilient Decentralized Federated Learning under Simultaneous Non-IID Heterogeneity and Concept Drift**  
> *Kartik Kothalkar (2026)* • ResearchGate Preprint • DOI: [`10.13140/RG.2.2.21993.12649`](https://doi.org/10.13140/RG.2.2.21993.12649)

---

## Overview
Existing Byzantine-resilient Decentralized Federated Learning (DFL) defenses (e.g., BALANCE, Multi-Krum, Trimmed Mean) rely on spatial distance thresholds. Under simultaneous Non-IID heterogeneity and Concept Drift, they suffer from **False-Quarantine Collapse**—mistaking honest drifted neighbors for Byzantine attackers and fragmenting graph connectivity.

**ChronoShield-DFL** resolves this paradox with a four-stage local defense at each node:
1. **Dual-Timescale Drift Detector** (validation-loss EMA trigger)
2. **Temporal Innovation Alignment** (cosine coherence with local drift trajectory)
3. **Loss-Guided Cross-Validation Screening** (on a small local validation buffer)
4. **Drift-Adaptive MAD Dispersion Bound & Centered Iterative Clipping**

---

## Repository Structure
- `experiments/chronoshield_sim.py` — Multi-seed simulation engine comparing `D-PSGD`, `CoordMedian`, `TrimmedMean`, `Multi-Krum`, `BALANCE`, and `ChronoShield-DFL` across 6 attacks (`none`, `sign_flip`, `gaussian`, `alie`, `ipm`, `adaptive_mimic`), 4 drift regimes (`sudden`, `gradual`, `recurring`, `staggered`), 4 graph topologies, and ablations.
- `experiments/generate_figures.py` — Generates publication-grade PDF/PNG figures from benchmark CSVs.
- `figures/` — Pre-generated benchmark plots (`fig1`–`fig7`).
- `ChronoShield_DFL_Paper.pdf` — Complete 53-page preprint with formal proofs and experimental evaluation.

---

## Quick Start
```bash
pip install numpy scipy pandas matplotlib networkx
python experiments/chronoshield_sim.py
python experiments/generate_figures.py
```

---

## Citation
```bibtex
@misc{kothalkar2026chronoshield,
  author       = {Kothalkar, Kartik},
  title        = {ChronoShield-DFL: Spectral-Temporal Disentanglement for Byzantine-Resilient Decentralized Federated Learning under Simultaneous Non-IID Heterogeneity and Concept Drift},
  year         = {2026},
  publisher    = {ResearchGate},
  doi          = {10.13140/RG.2.2.21993.12649},
  url          = {https://doi.org/10.13140/RG.2.2.21993.12649}
}
```
