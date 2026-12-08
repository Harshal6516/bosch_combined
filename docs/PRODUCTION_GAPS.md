# What this is not: production gaps

LogPulse is a hackathon prototype that replays historical logs on one machine. The brief places a full monitoring
platform, live production integration and Kubernetes out of scope. This page lists what would be needed before real use.

## What exists
- Every port is bound to `127.0.0.1`.
- Elasticsearch has user accounts with separate read and write roles.
- Optional dashboard password (`LOGPULSE_DASHBOARD_PASSWORD`), compared in constant time.
- An audit line for each human review and question (`outputs/audit.jsonl`).
- Container health checks and memory limits; `scripts/check_stack.py` to verify a restart.
- Secrets and email addresses are masked while parsing. Log text sent to the local model is treated as untrusted data.
- A run record (`outputs/manifest.json`) naming the code, data and model files behind each metric.

## What is missing
| Area | Gap |
|---|---|
| Transport | No TLS anywhere. The password travels unencrypted, so the app must not be exposed to a network. |
| Identity | One shared password. No user accounts, roles, single sign-on, lockout or rate limiting. |
| Audit | A local file that anyone with disk access can change. No retention policy. |
| Data protection | No encryption at rest. Masking covers secrets and emails only, not all personal data. |
| Availability | One node of each service, no replicas, no failover. |
| Backups | None. Elasticsearch data lives in one Docker volume. |
| Deployment | Docker Compose only. No cloud deployment, infrastructure as code or release process. |
| Monitoring | No metrics or alerting for LogPulse itself. |
| Scale | Not load tested. Parsing and indexing speed were measured on one laptop only. |
| Live data | Only the lab service runs live. The three datasets are replayed. |
| Models | No registry, approval step or automatic retraining. Drift is flagged for a person. |
