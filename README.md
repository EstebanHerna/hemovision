# HemoVision

**Early visual detection of bacterial growth in blood cultures using computer vision.**

HemoVision analyzes time-lapse photographs of blood culture bottles to detect the optical signature of bacterial growth (turbidity, redox color shift, microcolony aggregation) before automated systems (BacT/ALERT, BACTEC) trigger their CO2-based positivity alarm. It extracts optical features per frame, builds a per-bottle time series, and classifies growth onset with supervised learning.

## Why this matters

Sepsis is a leading cause of hospital mortality, and each hour of delay in appropriate antibiotic therapy increases mortality, especially in septic shock (Liu et al., 2017). Automated blood culture systems report positivity indirectly via CO2 with mean time-to-positivity between 9 and 22 hours depending on the organism (Mazzulli et al., 2023). HemoVision explores a complementary optical signal that may anticipate that alarm, as a low-cost tool for labs without high-end automated equipment and as an early-warning layer.

## Architecture

```
Time-lapse frames (per bottle, t0..tN)
    |
    v
[ROI extraction] --- fixed region of the liquid medium
    |
    v
[Optical features] - relative turbidity, GLCM texture, color-channel shift, frame delta vs t0
    |
    v
[Time series] ----- one feature vector per timestamp, per bottle
    |
    v
[Classification] -- Random Forest / SVM; ground truth = TTP (CFU count or automated system)
    |
    v
[Growth-onset estimate] - earliest timestamp where growth signal separates from control
```

## Project phases

| Phase | Scope | Data source | Status |
|-------|-------|-------------|--------|
| **0 - Feature pipeline** | ROI extraction, optical feature computation, time-series builder, baseline classifier on synthetic/controlled frames | Synthetic + controlled broth experiment | In progress |
| **1 - Controlled capture** | Time-lapse capture of ATCC strains in transparent broth, CFU ground truth | University microbiology lab | Planned |
| **2 - Clinical validation** | Real blood culture bottles vs automated-system TTP | Fundacion Santa Fe de Bogota | Planned |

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

## Development

Install the pre-commit hooks (ruff, mypy and a file-size guard) once after cloning:

```bash
pip install -e ".[dev]"
pre-commit install
pre-commit run --all-files   # run against the whole tree on demand
```

## Tech stack

- OpenCV + scikit-image (optical feature extraction)
- scikit-learn (Random Forest, SVM, time-series classification)
- FastAPI + Streamlit
- Docker, GitHub Actions CI, pytest, ruff, mypy, bandit

## Research context

Engineering backbone of a research collaboration between Systems Engineering and Microbiology at Universidad de los Andes (Bogota, Colombia). Related proposal: *Early Visual Detection of Bacterial Growth in Blood Cultures via Computer Vision* (Hernandez-Sulvara & Becerra, 2026).

## Authors

- **Esteban A. Hernandez Sulvara** — Systems Engineering, Universidad de los Andes
- **Paula A. Becerra Lara** — Microbiology, Universidad de los Andes

## License

MIT
