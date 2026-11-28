# Airfoil Pressure Distribution ($C_p$) Optimization via Adaptive SMC-DE

Selective Maximum Crossover Differential Evolution (SMC-DE) with co-located control-point moving-average ($n = 7$) modulation, per-candidate exponential $C_p$ momentum blending ($\beta = 0.90$), two-basin Phase-2 re-seeding, and adaptive cost-function switching for NACA 0012 inverse pressure distribution optimization across **Subsonic ($M = 0.55$)** and **Transonic ($M = 0.76$)** flight regimes.

## Repository Structure

```text
├── README.md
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


