# Market rents, sitting-tenant rents and interest rates in Winterthur

Alessio Bolla · Advanced Data Analytics, HEC Lausanne, autumn 2026

**Paper:** [`paper.pdf`](paper.pdf) · **Recorded talk (about 15 minutes):** [watch the video](https://drive.google.com/file/d/1WSrCzNhYKKcgechJYhQ7Jj7DcomhYiNS/view?usp=sharing)

## The question and the answer in brief

How far above sitting-tenant rents are the rents of flats advertised in Winterthur, and do mortgage
rates or vacancy help forecast asking rents, asking prices and the gross rental yield beyond a
simple trend?

- Advertised flats cost about **16%** more than sitting tenants pay for flats with the same number
  of rooms, and about **40%** more than tenants of cooperatives pay. The gap hardly changed between
  2017–19 and 2021–23.
- Adding the mortgage rate and the 10-year bond yield does not make ridge regression, a random
  forest, gradient boosting or a Gaussian process forecast 2023–2024 better in a way that holds up
  across validation years and robustness checks. All that the models can learn about rates comes
  from a single year, 2022.
- The vacancy rate is the more promising input, for asking rents.

## Reproducing the results

Everything runs in the course's Nuvolos workspace (Python 3.12) in about **four minutes**; no other
resource is needed. From the repository folder:

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the notebooks 02 to 07 in order, each in a new kernel, saves them with their
output, and rewrites every figure, table and number that the paper uses. It needs no shell, so it
works the same on Windows. On your own computer, first make a virtual environment
(`python -m venv .venv`, then `source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows).
A single notebook can also be run on its own, top to bottom, in JupyterLab or with
`jupyter nbconvert --execute --inplace code/04_models.ipynb`.

Random forests and boosting use a fixed seed, so a re-run reproduces every number exactly; after a
run, `git status` shows only the notebooks as changed (their run metadata).

### What each step does

0. `code/01_get_data.py` fetches the five raw files. **You do not need it:** the files the paper
   uses are already in `data/raw/`. It fetches only missing files; `--force` replaces them all.
1. `code/02_clean.ipynb` checks the raw files, computes the gross yield and the sampling noise of
   each median, turns the monthly rates into calendar-year means, and writes the panel and the
   rent-gap table to `data/processed/`.
2. `code/03_explore.ipynb` describes the market and measures the rent gap: figures 1–3,
   tables 1–2.
3. `code/04_models.ipynb` chooses the settings of ridge, the random forest and boosting by
   year-by-year cross-validation, for each target with three sets of inputs (trend only, plus
   rates, plus vacancy), and stores all forecasts: `results/predictions.csv`,
   `results/chosen_settings.json`, table 3.
4. `code/05_evaluate.ipynb` scores the forecasts on 2023–2024 against the last-value benchmark
   and looks at why the rates fail: tables 4–5, figures 4–6.
5. `code/06_robustness.ipynb` repeats the comparison under six changes of the setup: table 6.
6. `code/07_gp.ipynb` fits the Gaussian process on top of a linear trend: table 7, figure 7.

Shared code (sample design, input sets, the models, the Gaussian process and the writers of
numbers, tables and figures) is in `code/helpers.py`. Every number quoted in the paper's text is
stored in `results/numbers.json` by the notebook that computes it.

## Data and licences

All five raw files are public and need no account or key. They were fetched on 21 October 2026 and
are kept unchanged in `data/raw/` (with `download_log.txt`).

| File | Publisher and link | What it holds |
|---|---|---|
| `winterthur_asking_vs_existing_rents.csv` | City of Winterthur, resource `KTZH_00003156` ([opendata.swiss](https://opendata.swiss/en/dataset/angebots-und-bestandesmieten-in-winterthur-pro-stadtkreis-und-zimmerzahl)) | Mean asking and sitting-tenant rents by district, rooms and owner type, for 2017–19, 2019–21 and 2021–23 |
| `winterthur_listings_rent_price.csv` | City of Winterthur, resource `KTZH_00003153` ([opendata.swiss](https://opendata.swiss/en/dataset/mieten-und-kaufpreise-in-wohnungsinseraten-in-winterthur-nach-stadtkreisen)) | Percentiles of asking rents and asking prices per m² in listings, by district and flat age, 2016–2024 |
| `winterthur_vacancy.csv` | City of Winterthur, resource `KTZH_00002582` ([opendata.swiss](https://opendata.swiss/en/dataset/leerwohnungen-der-stadt-winterthur)) | Vacant flats and vacancy rate on 1 June, 1984–2026 |
| `snb_zikrepro.csv`, `snb_rendoblim.csv` | Swiss National Bank ([data.snb.ch](https://data.snb.ch)) | Monthly mortgage rates on new loans and Confederation bond yields |

**Terms of use.** On [opendata.swiss](https://opendata.swiss/en/terms-of-use) the vacancy data are
"open use" and the two rent datasets "open use, must provide the source"; the source is given in
the table above and in the paper's references. The
[SNB](https://www.snb.ch/en/srv/disclaimer_copyright) allows non-commercial use of its data. This
project is non-commercial.

**Vintage.** On 3 November 2026, after the files were fetched, the city revised its sitting-tenant
rents. The repository keeps the files as fetched, so the results can be reproduced; the paper says
how much the revision would change the gap.

## Paper and slides

`paper/paper.tex` (with `paper/references.bib`) reads the figures from `figures/` and the tables
from `results/tables/`. It uses SIAM's article class, which SIAM's licence keeps out of the
repository. To rebuild `paper.pdf`, take `siamart171218.cls` and `siamplain.bst` from the
[SIAM template on Overleaf](https://www.overleaf.com/latex/templates/template-for-siam-journals/cbbdwqgfhrkd)
(Menu → Download → Source), put them in `paper/`, and run in `paper/`:

```bash
pdflatex paper; bibtex paper; pdflatex paper; pdflatex paper
```

then copy `paper/paper.pdf` to the repository root. The slides (`presentation/slides.tex`) need
no extra files: run `pdflatex slides` twice in `presentation/`.

## Folders

| Path | Contents |
|---|---|
| `code/` | the download script, notebooks 02–07 and `helpers.py` |
| `data/raw/`, `data/processed/` | the data as fetched; the panel, rent-gap table and rate series made from them |
| `results/` | forecasts, chosen settings, cross-validation scores, `numbers.json`, and `tables/` (LaTeX) |
| `figures/` | every figure, as PDF (paper) and PNG (slides) |
| `paper/`, `presentation/` | LaTeX sources of the paper and the slides |
| `run_all.py`, `requirements.txt` | the run script and the pinned Python packages |

## Use of AI tools

Code and text were written with Claude Code (Anthropic). The paper's appendix states what it was
used for, and each code file says so in its header.
