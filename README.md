# Trust-Calibrated Claim Fusion: reproduction artifact

Code and result data for every table and figure in the paper *Between Voting and
Authority: Trust-Calibrated Claim Fusion for Conflicting Web Sources*.

The operator scores each candidate value `v` of a fact `f` by a power sum of the
trust of the sources that claim it, `W_p(f,v) = sum_{s claims v} w_{s,j}^p`.
Trust `w_{s,j}` is a Beta posterior per (source, attribute) learned from a small
pool of adjudicated facts. The exponent `p` is chosen per attribute by
cross-fitting on that pool. `p = 1` is trust-weighted voting, and `p = inf` (a
maximum) is authority selection.

Everything runs on one CPU. No accelerator, no network access at run time, and no
credentials of any kind are needed.

## Contents

```
code/
  lib/paths.py         filesystem layout (override with environment variables)
  lib/normalize.py     per-attribute canonicalizers (date-times, numbers, gates, author sets)
  lib/datasets.py      loaders for the three labelled corpora
  lib/fusion.py        claim-table representation and all baselines
  lib/tcf.py           trust posterior, power-sum operator, cross-fitting
  lib/online.py        streaming trust state and the streaming drivers
  build_corpora.py     canonicalize the corpora into data/proc
  prep_wdc.py          build the web product-offer claim table
  run_main.py          Table 4    accuracy and timing under equal supervision
  run_budget.py        Figure 2   accuracy against the adjudication budget
  run_online.py        Figure 3   streaming evaluation with real drift
  run_ablation.py      Table 6, Figure 4   ablations, sensitivity, fixed-exponent sweep, abstention
  run_casestudy.py     Table 7    learned per-(source, attribute) trust
  run_scale.py         Table 9    throughput and partition scaling
  run_studies.py       the remaining analyses, one sub-command each:
                         example   Table 1   running example
                         ceiling   Table 3   corpus statistics and candidate-recall ceiling
                         cluster   Table 4   paired bootstrap resampling whole entities
                         macro     Sec. 6.2  per-attribute (macro) and worst-attribute accuracy
                         coverage  Table 5   per-cell coverage of a fact-level budget
                         grid      Sec. 6.5  exponent grid widened with 32 and 64
                         dup       Table 8   exact, imperfect and unseen copies, cautious entry
                         pk        Figure 5  fixed exponents against k copies
                         wdc       Sec. 6.8  multi-claim share of the web corpus
  make_tex.py          table helpers used by make_tex21.py
  make_tex21.py        Tables 3, 4, 5, 6, 8, 9 as LaTeX
  tab_case_gen.py      Table 7 as LaTeX
  make_figs.py         Figures 1 to 5 as vector PDFs
  fill21.py            computes every number quoted in the prose
  report_numbers.py    prints those numbers, grouped by table and figure
  run_all.sh           runs the whole pipeline end to end
results/               the result files behind the paper
paper_assets/          the tables and figures exactly as included in the paper
data/raw/              put the downloaded corpora here (empty; see below)
data/proc/             canonicalized claim tables (written by build_corpora.py)
```

## Quick check without downloading anything

`results/` holds the outputs behind the paper, so every table, figure and number
in the text can be regenerated at once:

```bash
cd code
python make_tex21.py         # rewrites paper_assets/tab_*.tex
python tab_case_gen.py       # rewrites paper_assets/tab_case.tex
python make_figs.py          # rewrites paper_assets/figs/*.pdf
python report_numbers.py     # prints every number in the prose
```

`report_numbers.py` also writes `results/numbers.json`.

## Environment

Python 3.12 with

```
numpy>=2.0  pandas>=2.2  scipy>=1.13  scikit-learn>=1.5  pyarrow>=15  matplotlib>=3.8
```

`pip install -r requirements.txt` installs exactly these. The results were
produced with numpy 2.2, pandas 2.3, scipy 1.17, scikit-learn 1.8, pyarrow 23 and
matplotlib 3.10 on one 8-core laptop CPU (Intel i9-9880H) with 16 GB of RAM.
Every method runs single-threaded, except the partition-scaling measurement of
Table 9, which uses one process per partition.

## Getting the external data

The four corpora are public and are **not** redistributed here. Download them
into `data/raw` so that the layout below results.

### Flight, Stock and Book

These are the deep-web fusion corpora used throughout the truth-discovery
literature, published at

    http://lunadong.com/fusionDataSets.htm

Download and unpack, keeping the archive-internal directory names:

| File | URL | Unpacks to |
|---|---|---|
| `clean_flight.zip` | http://lunadong.com/datasets/clean_flight.zip | `data/raw/clean_flight/clean_flight/*-data.txt` |
| `flight_truth.zip` | http://lunadong.com/datasets/flight_truth.zip | `data/raw/flight_truth/flight_truth/*-truth.txt` |
| `clean_stock.zip` | http://lunadong.com/datasets/clean_stock.zip | `data/raw/clean_stock/clean_stock/stock-*.txt` |
| `nasdaq_truth.zip` | http://lunadong.com/datasets/nasdaq_truth.zip | `data/raw/nasdaq_truth/nasdaq_truth/stock-*.txt` |
| `book.zip` | http://lunadong.com/datasets/book.zip | `data/raw/book/book.txt` |
| `book_golden.txt` | http://lunadong.com/datasets/book_golden.txt | `data/raw/book_golden.txt` |

For example:

```bash
cd data/raw
for f in clean_flight flight_truth clean_stock nasdaq_truth book; do
  curl -O "http://lunadong.com/datasets/$f.zip" && unzip -q "$f.zip" -d "$f"
done
curl -O http://lunadong.com/datasets/book_golden.txt
```

Two points matter for the protocol:

* **Gold-producing sites are removed from the input.** The ground truth of Flight
  comes from the operating airlines and that of Stock from nasdaq.com, and those
  sites are also among the crawled sources. `lib/datasets.py` removes them from
  the fusion input (`FLIGHT_GOLD_SOURCES`, `STOCK_GOLD_SOURCES`), so no fused
  source can reproduce a label.
* **Book uses the hand-transcribed gold file.** Its ground truth is the author
  list transcribed from the covers of 100 books.

Flight spans 31 days from December 2011 to January 2012, and Stock 21 trading
days in July 2011.

### Web product offers

The throughput study uses the public web product-offer corpus published at

    https://webdatacommons.org/largescaleproductcorpus/v2020/

Follow the "offers corpus" download on that page. Convert the offer records into
a single parquet file named `data/raw/wdc_offers.parquet` with at least these
columns:

| column | meaning |
|---|---|
| `url` | offer URL; the pay-level domain of this URL is the source identifier |
| `cluster_id` | product cluster the offer belongs to |
| `title`, `brand`, `price`, `description` | the four fused attributes |

`prep_wdc.py` derives the source identifier from the URL. Only Table 9 and the
multi-claim share in Section 6.8 use this corpus.

## Full reproduction

```bash
cd code
bash run_all.sh                # or: bash run_all.sh /path/to/python
```

The stages, in the order the paper presents them:

| Paper item | Command |
|---|---|
| canonicalization | `python build_corpora.py` |
| Table 3 | `python run_studies.py ceiling` |
| Table 1 | `python run_studies.py example` |
| Table 4 | `python run_main.py --datasets flight,stock,book --budget 200 --seeds 5 --tag main` then `python run_studies.py cluster` |
| macro accuracy (Sec. 6.2) | `python run_studies.py macro --datasets flight,stock` |
| Figure 2 | `python run_budget.py --datasets flight,stock --seeds 5 --tag budget` |
| Table 5 | `python run_studies.py coverage` |
| Figure 3 | `python run_online.py --datasets flight,stock --budget 20 --seeds 3 --tag online` |
| Table 6, Figure 4 | `python run_ablation.py --datasets flight,stock,book --seeds 5 --budget 200` |
| widened grid (Sec. 6.5) | `python run_studies.py grid` |
| Table 7 | `python run_casestudy.py` |
| Table 8 | `python run_studies.py dup` |
| Figure 5 | `python run_studies.py pk` |
| Table 9 | `python prep_wdc.py && python run_scale.py && python run_studies.py wdc` |

Seeds are fixed inside each runner, so on the same library versions a rerun
reproduces the accuracy results. Accuracies are means over five seeds; the
duplication and fixed-exponent studies use three. The interval and p-value of
Table 4 come from a paired bootstrap that resamples whole entities (a flight, a
stock symbol, a book), 5000 resamples. Absolute timings depend on the host. The
timing ratios in the paper are measured with every method single-threaded in the
same process on the same machine.

## Notes on the protocol

* Every method, including each iterative baseline, receives the same pool of
  adjudicated facts. The iterative baselines clamp those facts to their known
  value inside the fixed-point iteration.
* Evaluation uses the gold facts left after the adjudication pool is drawn, so the
  fitting and evaluation facts are disjoint.
* The exponent and the posterior summary are chosen by K-fold cross-fitting
  inside the adjudication pool; nothing is tuned on evaluation facts.
* All methods share one canonicalization, so every method buckets values the same
  way.

## Directory overrides

`lib/paths.py` resolves everything relative to the artifact root. To keep data
elsewhere, set any of `TCF_ROOT`, `TCF_RAW`, `TCF_PROC`, `TCF_RESULTS` or
`TCF_ASSETS` before running.
