# Rack detector (Agent 2) vs the other teams on BGL

Full BGL, test period 2005-11-01 06:00 to 2006-01-04 16:05 (last 30%), unit = failure moment, an alert is right if it is on a failing rack from 60 minutes before until the failure ends. 'Random' = the same alerts moved to other times (10 shifts).

| Detector | Alerts/day | Alert moments/day | Detected | Early | Precision | Random precision | Lift |
|---|---|---|---|---|---|---|---|
| Ours: Agent 2, all alerts | 86.2 | 5.7 | 86% | 18% | 46% | 3% | 15.1x |
| Ours: Agent 2, serious only | 54.0 | 3.6 | 84% | 12% | 69% | 3% | 21.0x |
| Bosch_AI rules (1 h, whole file) | 4.3 | 3.7 | 80% | 10% | 66% | 5% | 12.6x |
| Bosch_AI rules, error spikes only | 3.5 | 3.5 | 77% | 9% | 66% | 6% | 11.9x |
| Bosch_AI rules, strict (5-min alert window) | 4.3 | 3.7 | 19% | 10% | 14% | 4% | 3.9x |
| Killerhunks rules (unseen + slow step) | 80.4 | 14.3 | 58% | 14% | 5% | 3% | 1.4x |
| Killerhunks rules + rate spikes | 148.4 | 16.0 | 92% | 22% | 39% | 4% | 10.2x |

Notes:
- Bosch_AI's own run used the first 400,000 lines, which end on 2005-06-14, before this test period starts.
- Bosch_AI alerts are hourly, so they get a 60-minute alert window; ours and Killerhunks' get 5 minutes.
- The other teams' rules are re-implemented from their code, not their programs, so small differences are possible.

## In the Evaluator's own "skill" measure
skill = (PR-AUC - base rate) / (1 - base rate); the Evaluator ignores models with skill < 0.10.

| Unit | Base rate | PR-AUC | Skill | Passes 0.10 |
|---|---|---|---|---|
| Rack x 5 min window (test period) | 0.31% | 0.476 | **0.474** | yes |
| Every log line (model D's test set) | 4.9% | 0.086 | 0.040 | no |
| Quiet window, failure in next 60 min | 2.7% | 0.027 | 0.000 | no |

The rack detector finds failing windows well (skill 0.47). It is not built to rate single lines, and it does not
predict failures on racks that are still quiet: forecasting is the Prediction Agent's job.

## Rebuild these numbers
After `python agents/bgl_stage.py` (writes `outputs/bgl_detector/`):

    python analysis/compare_teams.py     # -> outputs/team_comparison/{comparison.json, report.md}
    python analysis/skill_metric.py      # -> outputs/team_comparison/skill.json  (needs scikit-learn)
    python analysis/load_spike.py        # -> outputs/load_spike.json
