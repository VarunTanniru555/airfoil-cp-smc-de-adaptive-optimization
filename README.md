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

## Experimental Targets & Reference Data

Each regime directory includes the baseline NS RANS SST $k\text{-}\omega$ starting $C_p$ distributions (`aero_data.xlsx` for $M = 0.55$ and `cp_comp_M0.76.xlsx` for $M = 0.76$), the 901-point surface geometry (`std_naca0012_rans_pts.txt`), and precomputed surface normals (`airfoil_normals-RANS.csv`). Wind-tunnel experimental targets and skin-friction drag corrections ($C_{D,\text{target}} = C_{D,\text{exp}} - C_{D,\text{sf}}$) are built directly into the scripts:

| Regime | Mach | $\alpha$ | $C_{L,\text{target}}$ | $C_{D,\text{exp}}$ | Skin Friction ($C_{D,\text{sf}}$) | Pressure Drag Target ($C_{D,\text{target}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Subsonic** | `0.55` | `1.86°` | `0.204600` | `0.0086872` | `0.00616770` | `0.00251950` |
| **Subsonic** | `0.55` | `5.86°` | `0.617400` | `0.0111600` | `0.00616770` | `0.00499230` |
| **Transonic** | `0.76` | `1.86°` | `0.240000` | `0.0188000` | `0.00494565` | `0.01385435` |
| **Transonic** | `0.76` | `4.86°` | `0.496000` | `0.0640000` | `0.00385954` | `0.06014046` |

## Installation & Requirements

```bash
pip install numpy pandas openpyxl
```

## Commands to Run

### 1. Subsonic Cases ($M = 0.55$)
Navigate into the `subsonic/` folder:
```bash
cd subsonic
```

- **Subsonic $\alpha = 1.86^\circ$ (Strict 1% check only, 1,000 generations):**
  ```bash
  python smc_de_ctrl_subsonic_adaptive_expavg_cl.py --alpha 1.86
  ```

- **Subsonic $\alpha = 5.86^\circ$ (Parallel 1% strict OR 20% relaxed check, 1,000 generations):**
  ```bash
  python smc_de_ctrl_subsonic_adaptive_expavg_cl.py --alpha 5.86
  ```

---

### 2. Transonic Cases ($M = 0.76$)
Navigate into the `transonic/` folder:
```bash
cd transonic
```

- **Transonic $\alpha = 1.86^\circ$ (Parallel 1% strict OR 20% relaxed check, 1,000 generations):**
  ```bash
  python smc_de_ctrl_transonic_adaptive_expavg_cl.py --alpha 1.86
  ```

- **Transonic $\alpha = 4.86^\circ$ (Strict 1% check only, 1,000 generations):**
  ```bash
  python smc_de_ctrl_transonic_adaptive_expavg_cl.py --alpha 4.86
  ```

## Command-Line Argument & Configured Hyperparameters

Only `--alpha` is required on the command line (`1.86` or `5.86` for subsonic; `1.86` or `4.86` for transonic). All algorithm hyperparameters are preconfigured in each script:

| Parameter | Subsonic (`M = 0.55`) | Transonic (`M = 0.76`) | Description |
| :--- | :---: | :---: | :--- |
| `N_CANDIDATES` | `60` | `60` | Population size (Top `10%` receive Maximum Crossover) |
| `STENCIL` | `7` | `7` | Neighborhood moving-average stencil width ($n = 7$) |
| `TRANSFER_MODE` | `single` | `single` | Control-point to $C_p$ transfer mode |
| `BETA` | `0.90` | `0.90` | Exponential $C_p$ blending factor ($C_{p,\text{new}} = \beta C_{p,\text{old}} + (1-\beta) C_{p,\text{latest}}$) |
| `DELTA_FRAC` ($b_1$) | `0.05` | `0.15` | Control-point and $C_p$ perturbation bound fraction |
| `EPSILON_FRAC` ($b_2$) | `0.05` | `0.15` | Lift coefficient ($C_L$) feasibility tolerance fraction |
| `PHASE1_MIN_GENS` | `50` | `50` | Minimum Phase-1 generations before evaluating switch checks |
| `CONSEC_REQ` (Check 1) | `5` gens (`< 1%` init) | `5` gens (`< 1%` init) | Strict $1\%$ threshold streak (active for all cases) |
| `RELAXED_PCT` / `REQ` (Check 2) | `20%` / `20` gens (`5.86°` only) | `20%` / `10` gens (`1.86°` only) | Relaxed threshold streak (disabled for subsonic `1.86°` & transonic `4.86°`) |
| `W_CD` / `W_CL` | `0.90` / `0.10` | `0.90` / `0.10` | Phase-2 objective weights ($J = w_{CD} C_{D,\text{error}} + w_{CL} C_{L,\text{error}}$) |
| `MAX_GENERATIONS` | `1000` | `1000` | Total fixed generations per run |

## Generated Outputs

Upon completion, each execution automatically creates a dedicated `*_results/` directory inside the respective regime folder (`subsonic/` or `transonic/`). No additional post-processing scripts or manual steps are required; all numerical outputs and metadata are generated automatically in the following two files:

- **`*_cp_*.csv` (Optimized Surface Pressure & Control-Point Distribution):**  
  Tabulates point-by-point aerodynamic distributions across all 901 surface contour nodes (`Point_Index` 1–901), including the baseline RANS pressure coefficient (`Cp_Original`), initial and optimized control-point values (`Ctrl_Original`, `Ctrl_DE`), final exponentially blended pressure distribution (`Cp_DE_Blended`), and net perturbations (`Delta_Ctrl`, `Delta_Cp`).

- **`*_convergence_*.xlsx` (Multi-Sheet Optimization & Configuration Workbook):**  
  Consolidates the complete optimization history, final aerodynamic metrics, and exact run configuration into three structured worksheets:
  1. `Generation_Convergence` — Generation-by-generation progression (Generations 1–1000) of active phase, objective cost (`Best_Cost`, `Avg_Cost`), drag and lift errors (`Best_CD_Error`, `Avg_CD_Error`, `Best_CL_Error`), integrated aerodynamic coefficients (`CD_integrated`, `CL_integrated`), adaptive trigger streak counters, and cumulative function evaluations (`Cumulative_FE`).
  2. `Final_Result` — Summary record of final converged $C_L$, $C_D$, residual errors against experimental targets, phase-switch generation, trigger criterion satisfied, and total function evaluations.
  3. `Run_Config` — Automatically recorded table of all algorithm hyperparameters, Mach number, angle of attack, blending factor ($\beta$), perturbation bounds ($b_1, b_2$), Phase-2 weights ($w_{CD}, w_{CL}$), adaptive threshold values, and experimental targets used during the execution.


