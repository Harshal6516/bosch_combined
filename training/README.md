# Model training scripts

The trained results are already in `outputs/`. Run these from `training/` only to train again. All of them use public
datasets. Findings use the `Finding` record in `common.py`: score 0 to 1, higher means more unusual, with file and line
numbers. Pick thresholds on validation data and report metrics on test data only.

| Script | Data | Model |
|---|---|---|
| `a_openstack_sequence.py --kalaki` | OpenStack (Kalaki) sessions | LSTM next event |
| `b_openstack_timeseries.py --raw-dir <dir>` | OpenStack raw logs | time windows |
| `c_hdfs.py --model pca` or `--model lstm` | HDFS block sessions | PCA, LSTM |
| `d_bgl_line.py --log BGL.log` | BGL lines (supervised) | line classifier |

Each script writes `*_metrics.json` and `*_findings.jsonl`. The dashboard and the Evaluator read the scores from those
files. The Evaluator ignores a model that does not beat chance on its own test set.
