# Project G: Bayesian Inversion for Australasian Tektite Source Crater

A Bayesian statistical framework to jointly constrain the location and characteristics of the Australasian tektite source crater using multiple geochemical and distributional datasets.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

Use `--quick` for a short development run.

## Project Structure

- `src/` - Core Python modules (data, forward model, likelihood, priors, MCMC, diagnostics, analysis)
- `data/raw/` - Raw data CSVs
- `data/processed/` - Unified HDF5 database
- `results/` - MCMC outputs, plots
- `tests/` - Unit tests
