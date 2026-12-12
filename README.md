# Multi-Representation CNN for Lithography Hotspot Detection (ICCAD-12)

## Question
Does combining three layout views (original, Canny edges, Gaussian density) help a small CNN find lithography hotspots?

## Result
Six seeds per method, models selected on validation data only, exact Wilcoxon tests.
- No fusion method was significantly better than the best single view on most benchmarks.
- ICCAD-3: three-way fusion was significantly worse (p = 0.031).
- ICCAD-2: original beat original+edge in all six seeds (p = 0.031).

Full numbers: `results/summary.md`. Earlier single-seed claims were withdrawn;

## Files
- `run_experiments_v3_efficient.py`: training and evaluation
- `scripts/make_figures.py`: builds the figures in `figures/`
- `results/`: per-seed JSON and `summary.md`

## Reproduce
```bash
pip install -r requirements.txt
python run_experiments_v3_efficient.py --benches iccad3 iccad4 iccad5
python scripts/make_figures.py
```

Set `DATA_ROOT` in the script to your ICCAD-12 folder first. The dataset is not included; get it from http://www.ispd.cc/contests/12/
Earlier versions - hotspot detection part1 and part2 used different image sizes for reduction in the training time.
The .sh file is the same as part1 and part2 files but combined.
The run_experiments_v2_cached produces cache data for reduction in training time but takes up too much memory space.
So, reproduce with the final efficient version-run_experiments_v3.

## Limitations
- ICCAD-1 validation is saturated, so its thresholds are weakly determined.


## License
See `LICENSE`.
