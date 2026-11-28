# Airfoil Pressure Distribution ($C_p$) Optimization via Adaptive SMC-DE

Selective Maximum Crossover Differential Evolution (SMC-DE) with co-located control-point moving-average ($n = 7$) modulation, per-candidate exponential $C_p$ momentum blending ($\beta = 0.90$), two-basin Phase-2 re-seeding, and adaptive cost-function switching for NACA 0012 inverse pressure distribution optimization across **Subsonic ($M = 0.55$)** and **Transonic ($M = 0.76$)** flight regimes.

## Repository Structure

```text
├── README.md
├── .gitignore
├── subsonic/
│   ├── smc_de_ctrl_subsonic_adaptive_expavg_cl.py
│   ├── cp_integration_patch.py
│   ├── aero_data.xlsx
│   ├── airfoil_normals-RANS.csv
│   └── std_naca0012_rans_pts.txt
└── transonic/
    ├── smc_de_ctrl_transonic_adaptive_expavg_cl.py
    ├── cp_integration_patch.py
    ├── cp_comp_M0.76.xlsx
    ├── airfoil_normals-RANS.csv
    └── std_naca0012_rans_pts.txt
```

## Methodology & Case-Specific Trigger Logic

* **Control-Point Moving-Average Smoothing ($n = 7$):** Evolves 901 control points mapped to smooth surface $C_p$ distributions using a 7-point neighborhood moving average.
* **Exponential $C_p$ Momentum Blending:** Updates each candidate's pressure distribution every generation via $C_{p,\text{new}} = \beta\, C_{p,\text{old}} + (1 - \beta)\, C_{p,\text{latest}}$.
* **Two-Phase Adaptive Cost Switching (Active after Generation 50):**
  * **Phase 1 ($\text{Gen } 1\text{–}50+$):** Minimizes pure drag error $J = \vert{}C_D - C_{D,\text{target}}\vert{}$ subject to $\vert{}C_L - C_{L,\text{target}}\vert{} \le \epsilon_{CL}$.
  * **Phase 2 (Post-Trigger):** Re-seeds a two-basin population (Phase-1 best + $C_L$-centered basin) and switches to $J = w_{CD}\,C_{D,\text{error}} + w_{CL}\,C_{L,\text{error}}$ for the remainder of the 1,000-generation run.
  * **Trigger Rules (Anchored to Initial Best $C_{D,\text{error}}$):**
    * **Subsonic $\alpha = 1.86^\circ$ ($M = 0.55$):** Strict $1\%$ check **only** (`5` continuous generations $< 1\%$ of initial best $C_{D,\text{error}}$).
    * **Subsonic $\alpha = 5.86^\circ$ ($M = 0.55$):** Parallel Strict $1\%$ (`5` gens) **OR** Relaxed threshold (`20` gens $< 20\%$ of initial best $C_{D,\text{error}}$).
    * **Transonic $\alpha = 1.86^\circ$ ($M = 0.76$):** Parallel Strict $1\%$ (`5` gens) **OR** Relaxed threshold (`20` gens $< 20\%$ of initial best $C_{D,\text{error}}$).
    * **Transonic $\alpha = 4.86^\circ$ ($M = 0.76$):** Strict $1\%$ check **only** (`5` continuous generations $< 1\%$ of initial best $C_{D,\text{error}}$).

## Installation & Requirements

```bash
pip install numpy pandas matplotlib openpyxl
```

## Commands to Run

### 1. Subsonic Cases ($M = 0.55$)
Navigate into the `subsonic/` folder:
```bash
cd subsonic
```

* **Subsonic $\alpha = 1.86^\circ$ (Strict 1% check only, 1,000 generations):**
  ```bash
  python smc_de_ctrl_subsonic_adaptive_expavg_cl.py --alpha 1.86 --transfer single --beta 0.9 --b1 0.15 --b2 0.05 --max-generations 1000
  ```

* **Subsonic $\alpha = 5.86^\circ$ (Parallel 1% strict OR 20% relaxed check, 1,000 generations):**
  ```bash
  python smc_de_ctrl_subsonic_adaptive_expavg_cl.py --alpha 5.86 --transfer single --beta 0.9 --b1 0.15 --b2 0.05 --max-generations 1000 --relaxed-pct 0.20
  ```

---

### 2. Transonic Cases ($M = 0.76$)
Navigate into the `transonic/` folder:
```bash
cd transonic
```

* **Transonic $\alpha = 1.86^\circ$ (Parallel 1% strict OR 20% relaxed check, 1,000 generations):**
  ```bash
  python smc_de_ctrl_transonic_adaptive_expavg_cl.py --alpha 1.86 --transfer single --beta 0.9 --b1 0.15 --b2 0.15 --max-generations 1000 --relaxed-pct 0.20
  ```

* **Transonic $\alpha = 4.86^\circ$ (Strict 1% check only, 1,000 generations):**
  ```bash
  python smc_de_ctrl_transonic_adaptive_expavg_cl.py --alpha 4.86 --transfer single --beta 0.9 --b1 0.15 --b2 0.15 --max-generations 1000
  ```

## Command-Line Arguments

| Flag | Description | Default |
| :--- | :--- | :--- |
| `--alpha` | Angle of attack in degrees (`1.86` or `5.86` for subsonic; `1.86` or `4.86` for transonic) | `1.86` (sub) / `4.86` (trans) |
| `--transfer` | Control-point transfer mode (`single` or `dual`) | `single` |
| `--beta` | Exponential $C_p$ momentum blending factor ($0 \le \beta < 1$) | `0.90` |
| `--b1` | Control-point and $C_p$ perturbation bound fraction | `0.15` |
| `--b2` | Lift coefficient ($C_L$) feasibility tolerance fraction | `0.05` (sub) / `0.15` (trans) |
| `--relaxed-pct` | Relaxed threshold fraction of initial best $C_{D,\text{error}}$ (`0.0` disables Check 2) | Auto per $\alpha$ |
| `--w-cd` / `--w-cl` | Phase 2 objective weights on $C_{D,\text{error}}$ and $C_{L,\text{error}}$ | `0.90` / `0.10` |
| `--max-generations` | Total number of generations to execute | `1000` |

## Generated Outputs
Each run creates a dedicated `*_results/` directory containing:
* `*_cp_*.csv` — Original $C_p$, modulated control points, final blended $C_p$, and $\Delta C_p$ across all 901 surface points.
* `*_convergence_*.xlsx` — Full generation-by-generation convergence history (`Generation_Convergence`), final metrics (`Final_Result`), and run hyperparameters (`Run_Config`).
* `*_convergence_*.png` & `*_cp_distribution_*.png` — Three-panel convergence plots and inverted-$C_p$ surface distribution comparisons.


