# adult-classifier

Binary income classifier on UCI Adult. Research-agent v2 harness: one variant per branch (`r/<slug>`), one commit per cycle, metrics in `outputs/<variant>/seed_<N>.json`.

See the wiki at `projects/adult-classifier/` for the project index, leaderboard, and result docs.

## Run

```
pip install -r requirements.txt
./run_variant.sh <variant> <n-seeds>     # e.g. ./run_variant.sh baseline 5
```

Writes per-seed metrics to `outputs/<variant>/seed_<N>.json` and a summary to `outputs/<variant>/summary.json`.

Primary metric: val ROC-AUC (higher is better). Also reports F1, accuracy, and the mean/std across seeds so leaderboard admissions can check "beats beyond noise".
