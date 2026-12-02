# Day 3 scripts (Aarav)

These scripts produce every number in `Day3_submission_Aarav.pdf`.

| File | What it does |
|---|---|
| `fair.py` | Helper functions for the toy: grids, market step, fairness step, free money (defect) |
| `day3a.py` | Three-date toy: one fairness round done forwards vs backwards (12.5 → 1.09 vs 0) |
| `day3b.py` | Simulated paths: share of free money removed with price-only vs price + last-move inputs, at 2k / 20k / 200k paths |

## How to run

Run from this folder (it needs `numpy` and `scipy`):

```
python3 day3a.py
python3 day3b.py
```

`day3b.py` takes about a minute.
