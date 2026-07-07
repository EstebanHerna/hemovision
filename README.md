# HemoVision

**Early visual detection of bacterial growth in blood cultures using computer vision.**

HemoVision analyzes time-lapse photographs of blood culture bottles to detect the
optical signature of bacterial growth (turbidity, redox color shift, microcolony
aggregation) before automated systems (BacT/ALERT, BACTEC) trigger their
CO2-based positivity alarm. It extracts optical features per frame, builds a
per-bottle time series, and classifies growth onset with supervised learning.

> **Project status: Phase 0 (pipeline validation on synthetic data).** The
> feature-extraction, onset-detection and classification pipeline is complete and
> validated end to end on **computer-generated** series. It has **not** yet been
> validated on real blood cultures; controlled laboratory capture is Phase 1 and
> is pending. See [docs/RESULTS.md](docs/RESULTS.md) and
> [docs/phase1_protocol.md](docs/phase1_protocol.md).

## Why this matters

Sepsis is a leading cause of hospital mortality, and each hour of delay in
appropriate antibiotic therapy increases mortality, especially in septic shock
(Liu et al., 2017). Automated blood culture systems report positivity indirectly
via CO2 with mean time-to-positivity between 9 and 22 hours depending on the
organism (Mazzulli et al., 2023). HemoVision explores a complementary optical
signal that may anticipate that alarm, as a low-cost tool for labs without
high-end automated equipment and as an early-warning layer.

## Architecture

```mermaid
flowchart TD
    A[Time-lapse frames per bottle t0..tN] --> B[ROI extraction<br/>fixed liquid-medium region]
    B --> C[Optical features per frame<br/>relative turbidity, GLCM texture,<br/>hue shift, frame delta vs t0]
    C --> D[Per-bottle time series]
    D --> E[Feature aggregation<br/>slope, max variance,<br/>cumulative delta, onset frame]
    E --> F[Onset detection<br/>sigma separation from control]
    E --> G[Classifier<br/>Random Forest / SVM]
    F --> H[Growth-onset estimate]
    G --> I[growth / control + confidence]
    H --> J[FastAPI service and Streamlit demo]
    I --> J
```

Ground truth is the time-to-positivity: CFU count in the controlled experiment,
and the automated-system alarm in the clinical phase.

## Project phases

| Phase | Scope | Data source | Status |
|-------|-------|-------------|--------|
| **0 - Feature pipeline** | ROI extraction, optical features, time-series builder, baseline classifier | Synthetic series (this repo) | Complete |
| **1 - Controlled capture** | Time-lapse of ATCC strains in transparent broth, CFU ground truth | University microbiology lab | Designed, pending |
| **2 - Clinical validation** | Real blood culture bottles vs automated-system TTP | Hospital collaboration | Planned |

## Results (synthetic validation only)

On the 40-vial synthetic dataset the baseline separates growth from control with
perfect held-out and 5-fold cross-validated accuracy. **This is expected because
the synthetic classes are separable by construction; it validates that the
pipeline works end to end, not clinical performance.** Full numbers and the
honest interpretation are in [docs/RESULTS.md](docs/RESULTS.md).

## What exists vs what is missing

**Exists:** synthetic data generator, optical feature extraction, per-bottle time
series, sigma-separation onset detection, Random Forest / SVM baseline with
SHA-256-verified persistence, FastAPI service, Streamlit demo, an executed
walkthrough notebook, tests (97% coverage), CI (ruff, mypy 3.10-3.12, bandit,
pip-audit, gitleaks secret scanning, SBOM and Dependabot) and a container image.

**Missing (Phase 1):** real laboratory image capture, an inoculation and
photography protocol executed with ATCC strains, and validation of the optical
signal against a reference time-to-positivity. The code is ready to ingest that
real data without schema changes via `scripts/import_lab_capture.py`.

## Quick start

```bash
git clone https://github.com/EstebanHerna/hemovision.git
cd hemovision
pip install -e ".[dev]"

# Generate the synthetic validation dataset and train the baseline model
python scripts/generate_synthetic_series.py
python -m hemovision.training.train_baseline

# Run the feature pipeline on a sample frame sequence
python -m hemovision.cli analyze data/raw/sample_sequence/

# Launch the demo (requires the ui extra: pip install -e ".[ui]")
streamlit run app/streamlit_app.py

# Serve the API (requires the api extra: pip install -e ".[api]")
uvicorn hemovision.api.main:app --reload
```

Walk through the whole pipeline in [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## Development

Install the pre-commit hooks (ruff, mypy and a file-size guard) once after cloning:

```bash
pip install -e ".[dev]"
pre-commit install
pre-commit run --all-files   # run against the whole tree on demand
```

## Tech stack

- OpenCV + scikit-image (optical feature extraction)
- scikit-learn (Random Forest, SVM)
- FastAPI + Streamlit
- Docker, GitHub Actions CI, pytest, ruff, mypy, bandit

## Research context

Engineering backbone of a research collaboration between Systems Engineering and
Microbiology at Universidad de los Andes (Bogota, Colombia). Related proposal:
*Early Visual Detection of Bacterial Growth in Blood Cultures via Computer Vision*
(Hernandez-Sulvara & Becerra, 2026).

## Authors

- **Esteban A. Hernandez Sulvara** — Systems Engineering, Universidad de los Andes
- **Paula A. Becerra Lara** — Microbiology, Universidad de los Andes

## License

MIT
