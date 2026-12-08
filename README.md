# LogPulse: predictive incident intelligence

A multi-agent system that reads system logs, flags anomalies, links related alarms into incidents, predicts likely
failures and recommends preventive actions. Every alert is explained in plain English and backed by the exact log
lines. The language model runs locally (Ollama), and a person decides what to do.

## Where each part came from
This repository combines four team prototypes. The originals are unchanged.

| Part | Source repository |
|---|---|
| LangGraph workflow, correlation, prediction, recommendation, Advisor, pipeline, lab, dashboard (base) | `Bosch_AI` |
| BGL rack detector, streaming BGL parser, shared grader (`agents/anomaly_detector`, `agents/log_analyst`, `evaluation/`) | `Bosch-hackathon` |
| OpenStack VM boot-step timing detector (`agents/openstack_timing`) | `LogPulse` |
| Elasticsearch `_explain` on Advisor search results | `Bosch_AI_backup` |

`DEMO.md` holds the demo path and the honest limits. Measured results are shown by the dashboard.

No generated datasets are used. The one exception to public data is the lab: CPU, memory and response time measured from our
own toy service in containers, with faults triggered on purpose, and labelled as such wherever it appears.

## What is where
- `agents/`: log analysis, evaluator, correlation, prediction, recommendation, grader, service health, question
  answering, live agents. LangGraph orchestrates the workflow (`run_demo.py`) and the question answering (`rag.py`)
- `training/`: the model training scripts (see `training/README.md`)
- `pipeline/`: Vector, Kafka, Elasticsearch and Kibana (`docker-compose.yml`), indexer, setup scripts
- `app/api.py`: backend. `Dashboard_code/*/frontend`: React dashboard
- `lab/`: a small service run in limited containers to record real CPU and memory readings
- `tests/`: run each file with `python tests/<name>.py`. `test_offline.py`, `test_detector.py`, `test_llm_client.py` and the
  parser tests (`cd agents/log_analyst && python -m pytest tests`) need no data and run in CI. Most others need
  `outputs/`; `test_rag.py` needs the running API (`LOGPULSE_API` if it is not on port 8000)
- `scripts/`: fetch the data, check the running stack
- `docs/PRODUCTION_GAPS.md`: what is deliberately not built

## Not in this repository
Datasets, model outputs, trained models and the `.env` file. A fresh clone shows nothing until you add the data and run
the steps below.

## Out of scope, and kept out
- No full monitoring platform. Kafka, Elasticsearch and Kibana are a single-node local store for the demo.
- No Dynatrace or Grafana integration, no production connection, no Kubernetes or multi-cluster setup.
- Nothing touches shared infrastructure: every port binds to 127.0.0.1.

## Setup
Needs Python 3.12, Node 22, Docker Desktop, git, and (optional) Ollama with `qwen2.5:7b-instruct`.

    pip install -r requirements-dev.txt          # pinned: app, tests and slide deck
    python scripts/fetch_data.py                 # public datasets; safe to run again
    cd Dashboard_code/*/frontend && npm ci && npm run build && cd ../../..
    python agents/preflight.py                   # lists anything still missing, and how to get it
    pip install torch                            # only to train the sequence models

Two inputs cannot be downloaded: the lab recordings (made on your machine, step 3 below) and the team-model results
(`training/`). Without them the workflow skips what needs them and says so.

Create `.env` in the root (never commit it):

    LLM_CHAIN=ollama           # local model only; rules are the fallback
    OLLAMA_MODEL=qwen2.5:7b-instruct
    ELASTIC_PASSWORD=          # choose your own strong values for these five
    KIBANA_PASSWORD=
    KIBANA_KEY=                # 32 characters or more
    LOGPULSE_WRITER_PASSWORD=
    LOGPULSE_READER_PASSWORD=

## Run
1. Train the team models (`training/README.md`); their results go to `outputs/`.
2. Pipeline:

        cd pipeline
        docker compose --env-file ../.env up -d kafka elasticsearch kibana
        python setup_elastic.py && python kibana_dashboard.py
        docker compose --env-file ../.env up -d vector
        python indexer.py
        cd ..

3. Record the lab runs once (about 2 hours), as training, validation and test sets:

        python lab/run_lab.py 8 1 && python lab/run_lab.py 8 9
        LAB_DIR=lab_quiet LAB_PARALLEL=2 python lab/run_lab.py 8 17
        LAB_DIR=lab_test LAB_PARALLEL=2 python lab/run_lab.py 8 33
4. Run every agent: `python agents/run_demo.py --publish`. The first run parses all 4.7M BGL lines (about 5 minutes);
   later runs reuse `data/processed/`.
5. Dashboard and API: `cd pipeline && docker compose --env-file ../.env up -d app`, then open http://127.0.0.1:8000
6. Live agents over Kafka: `python agents/live.py memory_leak`

After a restart: `python scripts/check_stack.py`.

Everything binds to localhost. TLS is off. A dashboard password is optional (`LOGPULSE_DASHBOARD_PASSWORD` in `.env`);
without TLS it is not enough to expose the app to a network. See `docs/PRODUCTION_GAPS.md`.

Each workflow run writes `outputs/manifest.json` (code commit, data and model file hashes, settings),
`outputs/model_cards.md` and a line in `outputs/runs.jsonl`.
