# MLP + Differentiable NRTL Solver for VLE Prediction

End-to-end machine learning model for binary vapor-liquid equilibrium (VLE) prediction.
A neural network learns NRTL interaction parameters from molecular features alone,
with no pre-fitted parameters required. Physics is embedded as a differentiable layer.

> **Note:** This is a curated public showcase mirror containing the README, the four core
> notebooks (`notebooks/01`–`04`), and the V1 result plots (`results/plots/`). The `src/`
> package, datasets, and saved checkpoints live in the full project and are available on
> request. Sections below that reference `src/` or data files describe the full repository.

---

## What This Project Does

Standard thermodynamic modelling requires fitting NRTL parameters for each binary system
from experimental data before any prediction can be made. This project removes that step.

The model takes the physical properties of two pure components and predicts the NRTL
temperature coefficients that describe their mixture behavior. Those coefficients are passed
through a differentiable NRTL solver (pure physics, no learnable parameters) to compute
bubble-point pressure and vapor composition. The entire pipeline trains end-to-end on
experimental VLE observations.

```
Input: [Tb1, Tc1, Pc1, omega1, dipole1, MW1, Tb2, Tc2, Pc2, omega2, dipole2, MW2]
                              |
                            MLP
                              |
                  [A12, A21, B12, B21, alpha]
                              |
            Differentiable NRTL Solver  <-- physics, no weights
                              |
                     [P_pred, y1_pred]
                              |
         Loss = relative_error(P) + 10 * MSE(y1)
                              |
              Backpropagation into MLP
```

The NRTL solver computes:
- tau_ij = A_ij + B_ij / T  (interaction parameter, temperature-dependent)
- activity coefficients via the Renon-Prausnitz (1968) equations
- bubble-point pressure via modified Raoult's law
- vapor composition via Dalton's law

---

## Dataset

### Files

| File | Rows | Description |
|------|------|-------------|
| `vle_dataset_clean.csv` | 1,675 | Training data — system_id, comp1, comp2, T_K, x1, y1, P_kPa, Psat1_kPa, Psat2_kPa, source, data_type |
| `vle_dataset.csv` | 1,675 | Original — includes tau12, tau21, alpha; reference only, not for training |
| `components.csv` | 24 | Component physical properties and Psat equation parameters |
| `system_index.csv` | 67 | Literature NRTL parameters per system; used only for post-training comparison |

All data files are in the project root directory.

### Binary Systems: 67 systems, 25 datapoints each

| Chemical family | Systems | Examples |
|----------------|---------|---------|
| Alcohol + hydrocarbon | 17 | ethanol/cyclohexane, methanol/benzene |
| Hydrocarbon + hydrocarbon | 13 | benzene/cyclohexane, n-hexane/n-heptane |
| Alcohol + water | 10 | methanol/water, ethanol/water, 2-propanol/water |
| THF, acetonitrile, diethyl-ether | 10 | THF/water, acetonitrile/methanol |
| Ketone + water | 5 | acetone/water, MEK/water |
| Ester | 4 | ethyl-acetate/ethanol, ethyl-acetate/water |
| Alcohol + alcohol | 4 | methanol/ethanol, ethanol/1-propanol |
| Chlorinated | 4 | chloroform/methanol, chloroform/acetone |

Temperature range: 283 K to 373 K. Pressure range: approximately 1 kPa to 200 kPa.

### Data Quality Note

About 81% of rows (data_type = lit-NRTL-calc) come from NRTL parameters regressed
from real experimental data in the literature. The remaining 19% (data_type = NRTL-generated)
were computed directly from Perry's Chemical Engineers' Handbook Table 13-9 parameters.
The 19% synthetic rows are acceptable for V1 pipeline development and should be replaced
with direct experimental data in V2.

### Components: 24 Pure Components

Each component has 6 physical properties (MLP inputs) and Psat equation parameters
(for pre-computing Psat columns and for inference at new temperatures).

Physical properties: Tb (normal boiling point in K), Tc (critical temperature in K),
Pc (critical pressure in kPa), omega (acentric factor), dipole moment (Debye), MW (g/mol).

Psat equations:
- DIPPR 101 (13 components): ln(Psat/kPa) = C1 + C2/T + C5*ln(T) + C6*T^C7, T in Kelvin.
- Simple Antoine (11 components): log10(Psat/mmHg) = C1 - C2/(T_Celsius + C3).

---

## Model Architecture

### MLP: VLEParameterPredictor

- Input: 12 features (6 physical properties per component)
- 3 hidden layers, 128 units each, ReLU + BatchNorm + Dropout(0.1)
- 5 output heads, one per NRTL parameter

Output constraints:

| Parameter | Range | Reason |
|-----------|-------|--------|
| A12, A21 | unconstrained | Large deviations require large tau values |
| B12, B21 | [-3, 3] via tanh | Temperature dependence is moderate in this dataset |
| alpha | [0.1, 0.6] via sigmoid | Dataset maximum is 0.589 (acetone-water system) |

### NRTL Solver: NRTLSolver

No learnable parameters. PyTorch autograd differentiates through all operations.
Gradient path: loss -> P_pred -> NRTL equations -> [A12, A21, B12, B21, alpha] -> MLP.

---

## Setup

### Running on Google Colab (via Colab IDE extension)

Add this cell at the top of any notebook. Runs once per Colab session.

```python
!pip install -q torch numpy pandas matplotlib scikit-learn scipy pyyaml
```

Add the project root to the Python path so the src/ module is importable:

```python
import sys
sys.path.insert(0, '.')
```

### Local Environment (for code editing without GPU)

```bash
python -m venv vle_env
source vle_env/Scripts/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas matplotlib scikit-learn scipy pyyaml jupyter
```

---

## How to Run

Work through the notebooks in order. Each has a milestone that must pass before proceeding.

### Notebook 1: Solver Validation (notebooks/01_solver_test.ipynb)

Validates the physics layer before any training. Must pass completely.

- Confirms psat_dippr101 returns ~7.9 kPa for ethanol at 298 K
- Confirms NRTLSolver produces correct P and y1 for ethanol-cyclohexane with known parameters
- Confirms all 5 parameter gradients are nonzero (gradient flow check)
- Checks pure component limits: at x1=0, P should equal Psat2; at x1=1, P should equal Psat1

### Notebook 2: Data Exploration (notebooks/02_data_explore.ipynb)

Understand the dataset before training.

- Dataset shape, chemical family distribution, temperature and pressure ranges
- Verification that Psat columns in vle_dataset_clean.csv match recomputed values
- Distribution of vapor compositions and identification of azeotropic systems
- Count of lit-NRTL-calc vs NRTL-generated rows by family

### Notebook 3: Training (notebooks/03_training.ipynb)

Trains the full model end-to-end.

- Loads vle_dataset_clean.csv, builds 12-feature matrix, splits by system (not by row)
- Fits StandardScaler on training rows only, applies to val and test
- Trains with Adam optimizer and ReduceLROnPlateau scheduler
- Saves best model checkpoint and scaler to results/models/

### Notebook 4: Evaluation (notebooks/04_evaluation.ipynb)

Computes all metrics and generates all figures.

- AARD for pressure and vapor composition on the test set
- Separate AARD for lit-NRTL-calc vs NRTL-generated rows (see note in review_notes.md)
- P-xy diagrams for each test system
- Parity plots for pressure and vapor composition
- Bar chart of predicted NRTL parameters across test systems

---

## File Structure

```
project_root/
├── vle_dataset_clean.csv        training data (tau columns removed)
├── vle_dataset.csv              original with tau12/tau21/alpha — reference only
├── components.csv               Psat parameters and physical properties, 24 components
├── system_index.csv             literature NRTL parameters, 67 systems
├── src/
│   ├── antoine.py               psat_dippr101, psat_simple_antoine, compute_psat
│   ├── nrtl_solver.py           NRTLSolver (differentiable physics, no learnable params)
│   ├── model.py                 VLEParameterPredictor (MLP)
│   ├── dataset.py               VLEDataset (PyTorch Dataset)
│   ├── data_prep.py             load_data, build_feature_matrix, split_by_system
│   ├── train.py                 train, vle_loss, plot_training_history
│   └── evaluate.py              evaluate_model, plot_parity, plot_pxy, evaluate_by_data_type
├── notebooks/
│   ├── 01_solver_test.ipynb
│   ├── 02_data_explore.ipynb
│   ├── 03_training.ipynb
│   └── 04_evaluation.ipynb
├── configs/
│   └── default.yaml             all hyperparameters and paths
├── results/
│   ├── models/                  best_model.pt and scaler.pkl saved here
│   └── plots/                   figures saved here
├── review_notes.md              issues found in the V1 plan, with detailed explanations
├── requirements.txt
└── README.md
```

---

## Expected Results

| Metric | Acceptable | Good | Excellent |
|--------|-----------|------|-----------|
| AARD P on test systems | below 10% | below 5% | below 3% |
| AARD y1 on test systems | below 15% | below 8% | below 5% |

A per-system NRTL fit using literature parameters achieves roughly 1-2% AARD.
The V1 model predicts parameters for systems it has never seen, so 5-10% AARD P is strong.

---

## V1 Results (Actual)

Measured on the held-out test split (systems never seen during training). Candidate
configuration: dropout 0.10, weight decay 1e-5 (selected from a 9-run sweep).

| Metric | Result |
|--------|--------|
| Test AARD, pressure | 5.41% |
| Test AARD, vapor composition (y1) | 5.91% |
| Best per-system | system 42, AARD P 0.68% / AARD y1 1.81% |
| Worst per-system | system 62 (THF / methanol), AARD P 15.24% / AARD y1 21.91% |

These aggregate errors are strong for a model predicting interaction parameters from pure-component
properties alone, with no per-system fitting. For context, a direct per-system NRTL regression on the
same data reaches roughly 1-2% AARD.

### Honest assessment

V1 was evaluated against a six-condition promotion gate, and it did **not** pass all six:

- Aggregate test errors (AARD P 5.41%, AARD y1 5.91%) clear their 6% thresholds.
- It **fails** the worst-case condition: system 62 (THF / methanol) reaches 21.91% AARD y1,
  above the 15% cap. System 5 (ethanol / benzene) is also weak at 13.92%.
- The two worst systems involve interactions the 12 physical features cannot encode:
  ether-oxygen / alcohol solvation and aromatic OH-pi hydrogen bonding.

This is the motivation for V2, which adds hydrogen-bond donor/acceptor counts and an aromaticity
descriptor (12 features to 18) to give the model a basis to distinguish these systems.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| NaN loss after a few epochs | tau overflow in exp() | Change tau clamp from 10 to 8 in nrtl_solver.py |
| Loss flat from epoch 0 | Features all identical, or lr too low | Print features for two systems; confirm they differ |
| P predictions all the same value | MLP collapsed | Print model output for different batches |
| P wrong by factor of ~100 | Psat unit error | Verify psat_dippr101 gives ~7.9 kPa for ethanol at 298 K |
| Train loss down, val loss up | Overfitting | Increase dropout, reduce hidden_dim |
| y1 always near 0.5 | Gamma near 1 (ideal) | Print tau values mid-training; should be nonzero |

---

## V1 Limitations

- Physical property features only (12 features). Structurally similar molecules such as
  n-hexane and n-heptane have very similar features, which limits discrimination. V2 should
  add molecular fingerprints or graph-based features.
- Test set has approximately 10 systems (about 150 rows), so evaluation uncertainty is
  significant. Results are indicative, not statistically conclusive.
- 19% of training data is NRTL-generated rather than directly experimental.
- Temperature coefficients B12 and B21 are only well-identified when a binary pair appears
  at two or more temperatures. Most pairs in this dataset have exactly 2 temperature points.

---

## Roadmap

- V2: Replace NRTL-generated rows with experimental data. Add molecular fingerprints.
- V3: Replace MLP with graph neural network (atoms and bonds as input graph).
- V4: Expand to multicomponent systems.
- V5: Add excess enthalpy as a secondary prediction head.

---

## Key References

- Renon, H. & Prausnitz, J.M. (1968). AIChE Journal, 14(1), 135-144. (NRTL model)
- Smith, Van Ness & Abbott. Introduction to Chemical Engineering Thermodynamics, 7th ed. Ch. 12-13.
- Perry's Chemical Engineers' Handbook, 8th ed., Table 13-9.
- DECHEMA Chemistry Data Series, Vol. I.
