# Higgs Seeding Simulation

A Python project that compares social-network seed-selection strategies and
tests influence-spreading hypotheses on the Higgs Twitter dataset or on a
synthetic network.

## What It Compares

| Strategy | Meaning |
|---|---|
| Random | Random seed selection |
| Degree | Users with the largest out-degree |
| Betweenness | Users with high betweenness centrality |
| k-Core | Users with high k-core coreness |
| Core-Bridge | High-coreness users selected across communities |

The simulation runs these strategies through five influence models and evaluates
five report hypotheses, H1-H5.

## Quick Start

### Install dependencies

```powershell
python -m pip install numpy scipy networkx matplotlib pandas
```

Pandas is optional; the script can fall back to NumPy.

### Run a quick synthetic test

```powershell
python higgs_seeding_simulation.py --quick
```

Synthetic results are useful for checking the pipeline, not for drawing
conclusions about the real Higgs network.

### Run the default simulation

```powershell
python higgs_seeding_simulation.py
```

The default mode generates an 8,000-node synthetic network and performs 200
Monte Carlo runs per experiment cell.

## Use the Higgs Dataset

### Download and run

```powershell
python higgs_seeding_simulation.py --download --subsample 50000 --runs 50 --pivots 500
```

The script downloads and unzips the SNAP files into `higgs_data/`. The
`--subsample` option keeps a 50,000-node breadth-first sample so the run is
affordable.

### Use downloaded files directly

```powershell
python higgs_seeding_simulation.py `
  --edgelist higgs_data/higgs-social_network.edgelist `
  --activity higgs_data/higgs-activity_time.txt `
  --subsample 50000 `
  --runs 50 `
  --pivots 500
```

Omit `--subsample` to use the complete graph. Full-network runs require more
memory and substantially more time.

> In an edge `A B`, `A` follows `B`. The script reverses edges so that
> information flows from `B` to `A`.

## Influence Models

- **DD (primary)** - primary deterministic-discounted diffusion
- **DD low-lambda** - lower-probability DD diffusion
- **IC p=0.05** - Independent Cascade with 5% transmission probability
- **IC p=1/d_in** - Independent Cascade with degree-adjusted transmission
- **Linear Threshold** - activation after enough neighbours are active

Reach values are shown as percentages of users activated, with 95% confidence
intervals across Monte Carlo runs.

## Output

By default, results are saved in `results/`:

| File | Description |
|---|---|
| `simulation_report.txt` | Console output, tables, and hypothesis verdicts |
| `results.csv` | Reach, confidence intervals, coverage, and seed redundancy |
| `reach_by_budget.png` | Reach curves for each influence model |

Use another output directory with:

```powershell
python higgs_seeding_simulation.py --quick --out sample-results
```

The existing `results/` directory contains an example 50,000-node real-data
subsample, not a run over the complete network.

## Common Options

| Option | Default | Purpose |
|---|---:|---|
| `--quick` | Off | Fast smoke test |
| `--download` | Off | Download and unzip SNAP files |
| `--data-dir` | `higgs_data` | Downloaded-data directory |
| `--edgelist` | None | Follower-network file |
| `--activity` | None | Retweet/activity file |
| `--subsample` | 0 | Real-network BFS sample size |
| `--runs` | 200 | Monte Carlo runs per experiment |
| `--pivots` | 200 | Approximate-betweenness pivot count |
| `--ks` | `1 5 10 25 50` | Seed-budget sizes |
| `--thetas` | `0.05 0.10 0.20 0.40` | Core-Bridge thresholds |
| `--T` | 30 | Maximum diffusion rounds |
| `--seed` | 427 | Random seed |
| `--out` | `results` | Output directory |

Display every command-line option:

```powershell
python higgs_seeding_simulation.py --help
```

## Project Layout

```text
427final/
|-- higgs_seeding_simulation.py
|-- higgs_data/
|-- results/
|-- README.md
```

## Command used for data

``` text
python higgs_seeding_simulation.py --download --subsample 200000 --runs 20 --pivots 100 
```
