# Security Policy

## Supported versions

HemoVision is a research project under active development. Security fixes are
applied to the `main` branch and the latest tagged release.

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |
| < 0.1   | No        |

## Reporting a vulnerability

Report suspected vulnerabilities privately to the maintainers rather than
opening a public issue. Email ea.hernandezs1@uniandes.edu.co with a
description, reproduction steps and impact. Expect an acknowledgement within
five working days.

## Security review

A review of the codebase was performed against a nine-point checklist. Findings
and their status are recorded below.

| # | Item | Status | Notes |
| - | ---- | ------ | ----- |
| 1 | Zip-slip in archive extraction | Not applicable | No download or archive-extraction code exists; nothing is unpacked from untrusted archives. |
| 2 | Command injection via subprocess | Pass | No `subprocess`, `os.system` or `shell=True` usage anywhere in the source. |
| 3 | Hardcoded secrets and `.env` handling | Pass | No secrets, API keys or tokens in the source. `.env` and `.env.*` are in `.gitignore`; the service requires no secrets to run. |
| 4 | Dependency auditing | Pass | `pip-audit` runs in CI over runtime and development dependencies and is pinned as a dev dependency. |
| 5 | Size and DoS limits on inputs | Pass | The API caps JSON series length and CSV uploads (5 MB read cap, `.csv` only, row limit); the CSV parser enforces a row limit; the CLI caps the number of frames read from a sequence directory. |
| 6 | Container hardening | Pass | The Docker image runs as a non-root `hemovision` user and ships a `.dockerignore` that excludes source not needed at runtime, caches, tests, notebooks and any `.env`. |
| 7 | Model deserialization integrity | Pass | The baseline model is loaded through `load_verified_model`, which checks a committed SHA-256 digest before unpickling and rejects a tampered or corrupted file. |
| 8 | CI security jobs | Pass | Two workflows run on every push and pull request to `main`, plus a weekly schedule. `ci.yml` runs `ruff`, `bandit` (Python SAST), `mypy`, the test matrix and `pip-audit` (dependency CVEs); `security.yml` runs `gitleaks` secret scanning over the full history and regenerates the CycloneDX SBOM as a build artifact. Dependabot opens weekly update pull requests for the `pip` and `github-actions` ecosystems. Every workflow declares least-privilege `permissions: contents: read`. CodeQL is not wired because it requires a public repository or GitHub Advanced Security; enable it through GitHub default code-scanning setup if the repository is made public. |
| 9 | Documented security policy | Pass | This document records the review, reporting process and supported versions. |

### Deployment recommendations

- Terminate the API behind a reverse proxy that enforces a request body-size
  limit (for example `client_max_body_size` in nginx) in addition to the
  application-level upload cap.
- Do not load model files from untrusted sources; regenerate the model and its
  digest together with `python -m hemovision.training.train_baseline`.

## Audit

- Auditor: Internal security review
- Scope: `src/hemovision`, `scripts`, `app`, CI workflows and the container image
- Date: 2026-07-05

## Extended review

A second, deeper review was performed beyond the nine-point checklist.

| Area | Action | Result |
| ---- | ------ | ------ |
| Secret history scan | gitleaks 8.30.1 over the full commit history (`gitleaks git .`), wired into CI in `security.yml` | No leaks found across all commits |
| Software bill of materials | CycloneDX SBOM generated with `cyclonedx-py environment -o docs/sbom.json`, and regenerated on every CI run | `docs/sbom.json` (CycloneDX 1.6) |
| Automated dependency updates | Dependabot configured for `pip` and `github-actions`, weekly | Update pull requests raised automatically as fixes are published |
| Workflow hardening | Least-privilege `permissions: contents: read` on all workflows; GitHub Actions pinned to current major versions (`checkout@v7`, `setup-python@v6`) | No Node 20 deprecation warnings; no elevated token scopes |
| API rate limiting | Per-IP sliding-window cap of 30 requests / 60 s on `/analyze` and `/analyze/csv` | The over-budget request returns 429 |
| Input fuzzing | Property-based tests (hypothesis) drive `parse_series_csv` and `SeriesRequest` with NaN, infinity, empty, negative, ragged and mixed-type inputs | Every invalid input yields a controlled 4xx or `ValueError`, never a crash; the CSV parser was hardened to reject non-finite values and malformed CSV |
| HTTP hardening | Explicit non-wildcard CORS plus `X-Content-Type-Options`, `X-Frame-Options` and `Referrer-Policy` headers | Verified by tests |
| Container hardening | pip installs use `--no-cache-dir --no-compile` and `__pycache__` is stripped; non-root user; only port 8000 exposed | No pip cache or `.pyc` in the final image |

### Ongoing practice

- Secret scanning (`gitleaks`) and SBOM generation run automatically in CI on
  every push, pull request and weekly schedule via `security.yml`; the committed
  `docs/sbom.json` reflects the development environment, so regenerate it from the
  deployment environment (`.[api]` only) before publishing a release artifact.
- Dependabot proposes dependency and Action updates; review and merge them so
  fixes land promptly.

- Reviewer: Internal security review
- Date: 2026-07-06
