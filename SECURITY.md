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
| 8 | CI security jobs | Pass | The pipeline runs `pip-audit`, `bandit` and CodeQL (`security-and-quality`) on pushes and pull requests to `main`. |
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
