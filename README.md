# Gaussian Process Regression

Custom implementation of Gaussian Process Regression (GPR) with RBF kernel, evaluated on three real-world regression datasets and compared against Linear Regression and CART baselines.

**GitHub:** https://github.com/alexanderdz05/gaussian_process_regression

---

## Algorithm

We implement GPR from scratch following Algorithm 2.1 in Rasmussen & Williams (2006), *Gaussian Processes for Machine Learning*. The core components in `src/gpr.py` are:

- **RBF kernel:** `k(x, x') = σ_f² exp(−‖x−x'‖² / 2l²)`
- **Hyperparameter optimization:** L-BFGS-B minimization of the negative log marginal likelihood
- **Cholesky-based inference:** numerically stable training and prediction via `cho_factor` / `cho_solve`
- **Uncertainty quantification:** closed-form predictive variance per test point

No external GPR library is used. `scikit-learn` is used only for the Linear Regression and CART baselines, clearly labeled as such in each notebook.

---

## Repository Structure

```
gaussian_process_regression/
├── src/
│   └── gpr.py                  # Custom GPR implementation
├── notebooks/
│   ├── housing.ipynb           # Dataset 1: Housing price prediction
│   ├── concrete.ipynb          # Dataset 2: Concrete compressive strength
│   ├── energy_efficiency.ipynb # Dataset 3: Building heating load
│   └── download_data.ipynb     # Optional: re-download raw data files
├── data/
│   ├── housing.csv
│   ├── concrete.csv
│   └── energy_efficiency.csv
├── tests/
│   └── test_gpr.py             # Unit tests for src/gpr.py
├── requirements.txt
└── README.md
```

---

## Environment Setup

**Python 3.10+** is required.

```bash
pip install -r requirements.txt
```

Key dependencies: `numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`, `jupyter`.

---

## Data

All three datasets are included in `data/` and can be used directly — no download step needed.

| Dataset | Source | Rows | Features | Target |
|---|---|---|---|---|
| `housing.csv` | [Kaggle](https://www.kaggle.com/datasets/endofnight17j03/housing) | 545 | 12 | Sale price (INR) |
| `concrete.csv` | [UCI / Kaggle](https://www.kaggle.com/datasets/elikplim/concrete-compressive-strength-data-set) | 1030 | 8 | Compressive strength (MPa) |
| `energy_efficiency.csv` | [UCI ML Repository](https://archive.ics.uci.edu/dataset/242/energy+efficiency) | 768 | 8 | Heating load (kWh/m²) |

To re-download the raw files, run all cells in `notebooks/download_data.ipynb`.

---

## Preprocessing

Applied consistently across all three notebooks:

1. **Encode categoricals** (housing only) — yes/no columns → 0/1; furnishing status → 0/1/2
2. **70 / 15 / 15 train/val/test split** using `random_state=42`
3. **Standardize features** — `StandardScaler` fit on training set only, applied to val and test
4. **Standardize target** — zero-mean, unit-variance normalization fit on training set; GPR predictions are inverse-transformed back to original scale before evaluation
5. **Baselines** — Linear Regression and CART are trained on standardized features, raw target

---

## Reproducing Results

```bash
# 1. Clone the repo
git clone https://github.com/alexanderdz05/gaussian_process_regression.git
cd gaussian_process_regression

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run tests
python -m pytest tests/test_gpr.py -v

# 4. Run notebooks (open in Jupyter and run all cells)
jupyter notebook notebooks/housing.ipynb
jupyter notebook notebooks/concrete.ipynb
jupyter notebook notebooks/energy_efficiency.ipynb
```

---

## Results

| Dataset | Model | RMSE | MAE | R² |
|---|---|---|---|---|
| Housing | Linear Regression | 1,128,572 | 850,902 | **0.703** |
| Housing | CART | 1,681,178 | 1,179,500 | 0.342 |
| Housing | GPR | 1,147,625 | 885,354 | 0.693 |
| Concrete | Linear Regression | 9.955 MPa | 7.881 MPa | 0.604 |
| Concrete | CART | 6.215 MPa | 4.378 MPa | 0.846 |
| Concrete | **GPR** | **6.033 MPa** | **4.387 MPa** | **0.855** |
| Energy Efficiency | Linear Regression | 2.774 kWh/m² | 2.072 kWh/m² | 0.922 |
| Energy Efficiency | CART | 0.602 kWh/m² | 0.397 kWh/m² | 0.996 |
| Energy Efficiency | **GPR** | **0.498 kWh/m²** | **0.358 kWh/m²** | **0.998** |

---

## References

- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*. MIT Press.
- Wang, J. (2021). *An Intuitive Tutorial to Gaussian Processes Regression*. arXiv:2009.10862.
- Yeh, I-C. (1998). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797–1808.
