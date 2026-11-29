# =============================================================================
# smc_de_ctrl_transonic_adaptive_expavg_cl.py -- Selective Maximum Crossover (SMC) DE
# with Co-located Control-Point Moving-Average (n = 7) Cp Modulation,
# Adaptive Cost Switching (after Gen 50, anchored to Initial Best CD_error:
#   - alpha = 4.86: Strict 1% check ONLY (5 continuous gens < 1% init error)
#   - alpha = 1.86: Parallel Strict 1% OR 20% Relaxed check),
# Two-Basin Phase-2 Population Re-Seeding (Phase-1 Best + CL-Centered Basin),
# Full Fixed-Generation Execution (1,000 generations without early break),
# and Per-Candidate Exponential Cp Blending:
#   cp_new = 0.90 * cp_old + 0.10 * cp_latest   (every gen, every candidate)
#
# Transonic Mach 0.76 | alpha = 4.86 & 1.86
# =============================================================================

import argparse
import os
import time
import numpy as np
import pandas as pd

import cp_integration_patch as patch

# =============================================================================
# HARDCODED HYPERPARAMETERS (Selective Maximum Crossover DE -- Transonic M = 0.76)
# =============================================================================
N_CANDIDATES       = 60
N_CL_RETRIES       = 10

F_LOW              = -2.0
F_HIGH             =  2.0
K                  =  0.5
CR                 =  0.8

# Selective Maximum Crossover (SMC) parameters
PCT_BEST           = 0.10   # Top 10% (6 candidates) receive Maximum Crossover
SMC_MAX_ITER       = 3      # Coordinate/block sweeps per top candidate
SMC_BLOCK_SIZE     = 30     # Block size along 901 contour (~30 blocks/sweep)

TRANSFER_MODE      = "single"
DELTA_FRAC         = 0.15   # b1 = 0.15 Cp & Control-Point perturbation bound
EPSILON_FRAC       = 0.15   # b2 = 0.15 CL feasibility tolerance fraction
BETA               = 0.90   # beta in cp_new = beta*cp_old + (1-beta)*cp_latest
STENCIL            = 7      # n = 7 neighborhood moving average
LE_INDEX           = 451

# Adaptive switching parameters (active after PHASE1_MIN_GENS)
PHASE1_MIN_GENS    = 50     # First 50 generations strictly Phase 1
CONSEC_REQ         = 5      # Check 1 (Strict): 5 continuous gens < 1% of initial best error
RELAXED_PCT        = 0.20   # Check 2 (Relaxed): < 20% of initial best error (enabled for 1.86, disabled for 4.86)
RELAXED_CONSEC_REQ = 10     # Check 2 (Relaxed): 10 continuous gens below relaxed threshold
MAX_GENERATIONS    = 1000   # Total generations to run

# Phase 2 cost weights: J = W_CD * CD_error + W_CL * CL_error
W_CD               = 0.90
W_CL               = 0.10

CP_DATA_PATH       = "cp_comp_M0.76.xlsx"

CASE_TARGETS = {
    4.86: {
        "sheet":     "a4.86",
        "cl_target": 0.4960,
        "cd_exp":    0.0640,
        "sf_drag":   0.00385954,   # CD_target = 0.06014046
    },
    1.86: {
        "sheet":     "a1.86",
        "cl_target": 0.2400,
        "cd_exp":    0.0188,
        "sf_drag":   0.00494565,   # CD_target = 0.01385435
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Transonic M=0.76 SMC-DE with Adaptive Cost (1%-only for 4.86, Relaxed+1% for 1.86)"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        choices=[4.86, 1.86],
        default=4.86,
        help="Angle of attack: 4.86 or 1.86 (default: 4.86)"
    )
    args, _ = parser.parse_known_args()
    return args.alpha


# =============================================================================
# CONTROL-POINT MOVING-AVERAGE & EXPONENTIAL BLENDING OPERATORS
# =============================================================================
def neighborhood_average(arr_901, stencil=STENCIL):
    assert len(arr_901) == 901
    k = stencil // 2
    out = np.array(arr_901, dtype=float, copy=True)

    # Lower surface: 0-indexed 0..449 (1-indexed 1..450)
    for i in range(k, 450 - k):
        out[i] = np.mean(arr_901[i - k : i + k + 1])

    # Upper surface: 0-indexed 451..900 (1-indexed 452..901)
    for i in range(451 + k, 901 - k):
        out[i] = np.mean(arr_901[i - k : i + k + 1])

    return out


def cp_to_control_points(cp_901, stencil=STENCIL):
    return neighborhood_average(cp_901, stencil=stencil)


def control_points_to_cp(ctrl_901, cp_lb, cp_ub, stencil=STENCIL):
    cp_recon = neighborhood_average(ctrl_901, stencil=stencil)
    return np.clip(cp_recon, cp_lb, cp_ub)


def control_points_to_cp_blended(ctrl_901, cp_old, cp_lb, cp_ub, stencil=STENCIL, beta=BETA):
    cp_latest = neighborhood_average(ctrl_901, stencil=stencil)
    cp_new    = beta * cp_old + (1.0 - beta) * cp_latest
    return np.clip(cp_new, cp_lb, cp_ub)


# =============================================================================
# TRANSONIC CP DATA LOADER (cp_comp_M0.76.xlsx)
# =============================================================================
def load_transonic_cp(alpha_case):
    if not os.path.exists(CP_DATA_PATH):
        raise FileNotFoundError(f"Missing {CP_DATA_PATH}")

    cfg = CASE_TARGETS[alpha_case]
    df = pd.read_excel(CP_DATA_PATH, sheet_name=cfg["sheet"], header=None)

    sub = df.iloc[5:456, [14, 15, 16]].copy()
    sub.columns = ["x", "lower", "upper"]
    for col in ["x", "lower", "upper"]:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    if np.isnan(sub["upper"].iloc[-1]):
        sub.iloc[-1, sub.columns.get_loc("upper")] = sub["lower"].iloc[-1]

    lower_le_to_te = sub["lower"].to_numpy(dtype=float)
    upper_le_to_te = sub["upper"].to_numpy(dtype=float)

    cp_original = np.concatenate([lower_le_to_te[::-1], upper_le_to_te[1:]])
    if len(cp_original) != 901 or np.isnan(cp_original).any():
        raise ValueError(f"Invalid 901-pt Cp array constructed for alpha={alpha_case}")

    cl_target = cfg["cl_target"]
    cd_exp    = cfg["cd_exp"]
    sf_drag   = cfg["sf_drag"]
    cd_target = cd_exp - sf_drag
    return cp_original, cl_target, cd_target, cd_exp, sf_drag


def compute_bounds(ref_array, b1=DELTA_FRAC):
    delta = b1 * np.abs(ref_array)
    return ref_array - delta, ref_array + delta


def initialize_normals():
    print("Initialising airfoil normals (one-time cost)...")
    airfoil_normals = patch.main()
    print(f"Normals computed for {len(airfoil_normals)} surface points.")
    return airfoil_normals


def call_patch(cp_array_901, alpha, airfoil_normals):
    cp_dict = {i + 1: float(cp_array_901[i]) for i in range(901)}
    cl_int, cd_int = patch.compute_CL_CD(airfoil_normals, cp_dict, alpha)
    return float(cl_int), float(cd_int)


# =============================================================================
# COST FUNCTION & SELECTIVE MAXIMUM CROSSOVER (SMC) OPERATORS
# =============================================================================
def compute_cost(cd_err, cl_err, phase, w_cd=W_CD, w_cl=W_CL):
    if phase == 1:
        return cd_err
    return w_cd * cd_err + w_cl * cl_err


def generate_mutant(population, i, lb, ub):
    available = [x for x in range(N_CANDIDATES) if x != i]
    a, b, c   = np.random.choice(available, 3, replace=False)
    F         = np.random.uniform(F_LOW, F_HIGH)
    dim       = len(population[i])
    return [
        np.clip(
            population[i][j] + K * (population[a][j] - population[i][j])
                              + F * (population[b][j] - population[c][j]),
            lb[j], ub[j]
        )
        for j in range(dim)
    ]


def uniform_crossover(mutant, parent):
    dim = len(parent)
    forced_idx = np.random.randint(0, dim)
    return [mutant[j] if (j == forced_idx or np.random.random() < CR) else parent[j]
            for j in range(dim)]


def evaluate_control_candidate_blended(ctrl_trial, cp_old_i, alpha, cl_target, cd_target,
                                       epsilon_cl, airfoil_normals, cp_lb, cp_ub,
                                       phase):
    cp_new = control_points_to_cp_blended(
        np.array(ctrl_trial), cp_old_i, cp_lb, cp_ub, stencil=STENCIL, beta=BETA
    )
    cl_int, cd_int = call_patch(cp_new, alpha, airfoil_normals)
    cl_err   = abs(cl_int - cl_target)
    cd_err   = abs(cd_int - cd_target)
    cl_ok    = (cl_err <= epsilon_cl)
    cost     = compute_cost(cd_err, cl_err, phase, w_cd=W_CD, w_cl=W_CL)
    return cost, cd_err, cl_err, cl_ok, cl_int, cd_int, cp_new


def maximum_crossover_control_blended(mutant, parent, cp_old_i, alpha, cl_target, cd_target,
                                      epsilon_cl, airfoil_normals, cp_lb, cp_ub,
                                      phase):
    dim = len(parent)
    fe_used = 0
    trial = None
    best_cp_new = cp_old_i.copy()
    best_cost = np.inf
    best_cd_err = np.inf
    best_cl_err = np.inf
    cl_satisfied = False

    for _ in range(N_CL_RETRIES):
        cand = uniform_crossover(mutant, parent)
        cost, cd_e, cl_e, cl_ok, _, _, cp_cand = evaluate_control_candidate_blended(
            cand, cp_old_i, alpha, cl_target, cd_target,
            epsilon_cl, airfoil_normals, cp_lb, cp_ub, phase
        )
        fe_used += 1
        if cl_ok:
            trial = cand
            best_cp_new = cp_cand
            best_cost = cost
            best_cd_err = cd_e
            best_cl_err = cl_e
            cl_satisfied = True
            break

    if not cl_satisfied:
        return parent[:], cp_old_i.copy(), np.inf, np.inf, np.inf, False, fe_used

    modified = trial[:]
    blocks = [(start, min(start + SMC_BLOCK_SIZE, dim))
              for start in range(0, dim, SMC_BLOCK_SIZE)]

    for _ in range(SMC_MAX_ITER):
        change_flag = False
        for b_start, b_end in blocks:
            for j in range(b_start, b_end):
                if abs(modified[j] - mutant[j]) < abs(modified[j] - parent[j]):
                    modified[j] = parent[j]
                else:
                    modified[j] = mutant[j]

            cost, cd_e, cl_e, cl_ok, _, _, cp_mod = evaluate_control_candidate_blended(
                modified, cp_old_i, alpha, cl_target, cd_target,
                epsilon_cl, airfoil_normals, cp_lb, cp_ub, phase
            )
            fe_used += 1

            if cl_ok and cost < best_cost:
                trial[b_start:b_end] = modified[b_start:b_end]
                best_cp_new = cp_mod
                best_cost = cost
                best_cd_err = cd_e
                best_cl_err = cl_e
                change_flag = True
            else:
                modified[b_start:b_end] = trial[b_start:b_end]

        if not change_flag:
            break

    return trial, best_cp_new, best_cost, best_cd_err, best_cl_err, True, fe_used


def build_cl_directed_population(ctrl_original, ctrl_lb, ctrl_ub, cp_lb, cp_ub,
                                 alpha_case, cl_target, airfoil_normals,
                                 n_pop=N_CANDIDATES):
    magnitudes = [DELTA_FRAC * frac for frac in (0.15, 0.35, 0.55, 0.70, 0.85, 1.00)]
    sign_combos = [(+1, -1), (-1, +1), (+1, +1), (-1, -1)]
    abs_ctrl = np.abs(ctrl_original)

    best_base = ctrl_original.copy()
    best_cl_err = np.inf

    for mag in magnitudes:
        for s_low, s_up in sign_combos:
            cand = ctrl_original.copy()
            cand[:451] += s_low * mag * abs_ctrl[:451]
            cand[451:] += s_up  * mag * abs_ctrl[451:]
            cand = np.clip(cand, ctrl_lb, ctrl_ub)
            cp_cand = control_points_to_cp(cand, cp_lb, cp_ub, stencil=STENCIL)
            cl_c, _ = call_patch(cp_cand, alpha_case, airfoil_normals)
            err = abs(cl_c - cl_target)
            if err < best_cl_err:
                best_cl_err = err
                best_base = cand.copy()

    local_span = min(0.02, 0.4 * DELTA_FRAC) * abs_ctrl
    population = [best_base.tolist()]
    for _ in range(n_pop - 1):
        jitter = np.random.uniform(-local_span, local_span)
        cand = np.clip(best_base + jitter, ctrl_lb, ctrl_ub)
        population.append(cand.tolist())

    return population


def rediversify_two_basin_for_phase2(best_ctrl_solution, best_cp_solution,
                                     ctrl_original, ctrl_lb, ctrl_ub, cp_lb, cp_ub,
                                     alpha_case, cl_target, cd_target, epsilon_cl,
                                     airfoil_normals):
    n_half = N_CANDIDATES // 2
    base_ctrl = np.array(best_ctrl_solution, dtype=float)
    base_cp   = best_cp_solution.copy()

    population = [None] * N_CANDIDATES
    pop_cp_old = [None] * N_CANDIDATES
    costs      = [np.inf] * N_CANDIDATES
    cd_errs    = [np.inf] * N_CANDIDATES
    cl_errs    = [np.inf] * N_CANDIDATES
    fe_count   = 0

    cl_0, cd_0 = call_patch(base_cp, alpha_case, airfoil_normals)
    fe_count += 1
    cd_e0 = abs(cd_0 - cd_target)
    cl_e0 = abs(cl_0 - cl_target)
    population[0] = base_ctrl.tolist()
    pop_cp_old[0] = base_cp.copy()
    if cl_e0 <= epsilon_cl:
        costs[0]   = compute_cost(cd_e0, cl_e0, phase=2)
        cd_errs[0] = cd_e0
        cl_errs[0] = cl_e0

    cl_basin_pop = build_cl_directed_population(
        ctrl_original, ctrl_lb, ctrl_ub, cp_lb, cp_ub,
        alpha_case, cl_target, airfoil_normals, n_pop=N_CANDIDATES - n_half
    )
    for k_idx, ctrl_k in enumerate(cl_basin_pop):
        slot = n_half + k_idx
        cp_k = control_points_to_cp(np.array(ctrl_k), cp_lb, cp_ub, stencil=STENCIL)
        cl_k, cd_k = call_patch(cp_k, alpha_case, airfoil_normals)
        fe_count += 1
        cd_ek = abs(cd_k - cd_target)
        cl_ek = abs(cl_k - cl_target)
        population[slot] = ctrl_k
        pop_cp_old[slot] = cp_k
        if cl_ek <= epsilon_cl:
            costs[slot]   = compute_cost(cd_ek, cl_ek, phase=2)
            cd_errs[slot] = cd_ek
            cl_errs[slot] = cl_ek

    alphas_interp = np.linspace(0.05, 0.95, n_half - 1)
    for idx_i, lam in enumerate(alphas_interp, start=1):
        ctrl_ref = np.array(cl_basin_pop[idx_i % len(cl_basin_pop)], dtype=float)
        cp_ref   = pop_cp_old[n_half + (idx_i % len(cl_basin_pop))]

        ctrl_mix = np.clip((1.0 - lam) * base_ctrl + lam * ctrl_ref, ctrl_lb, ctrl_ub)
        cp_mix   = np.clip((1.0 - lam) * base_cp   + lam * cp_ref,   cp_lb,   cp_ub)

        cl_m, cd_m = call_patch(cp_mix, alpha_case, airfoil_normals)
        fe_count += 1
        cd_em = abs(cd_m - cd_target)
        cl_em = abs(cl_m - cl_target)
        if cl_em <= epsilon_cl:
            population[idx_i] = ctrl_mix.tolist()
            pop_cp_old[idx_i] = cp_mix
            costs[idx_i]      = compute_cost(cd_em, cl_em, phase=2)
            cd_errs[idx_i]    = cd_em
            cl_errs[idx_i]    = cl_em
        else:
            population[idx_i] = ctrl_ref.tolist()
            pop_cp_old[idx_i] = cp_ref.copy()
            costs[idx_i]      = costs[n_half + (idx_i % len(cl_basin_pop))]
            cd_errs[idx_i]    = cd_errs[n_half + (idx_i % len(cl_basin_pop))]
            cl_errs[idx_i]    = cl_errs[n_half + (idx_i % len(cl_basin_pop))]

    return population, pop_cp_old, costs, cd_errs, cl_errs, fe_count


# =============================================================================
# MAIN TRANSONIC SMC-DE ADAPTIVE LOOP (FULL 1000 GENERATIONS)
# =============================================================================
def run_transonic_smc_de_adaptive(alpha_case):
    n_best            = max(1, int(round(N_CANDIDATES * PCT_BEST)))
    use_relaxed_check = (alpha_case == 1.86)
    effective_rel_pct = RELAXED_PCT if use_relaxed_check else 0.0

    cp_original, cl_target, cd_target, cd_exp, sf_drag = load_transonic_cp(alpha_case)

    ctrl_original    = cp_to_control_points(cp_original, stencil=STENCIL)
    ctrl_lb, ctrl_ub = compute_bounds(ctrl_original, DELTA_FRAC)
    cp_lb, cp_ub     = compute_bounds(cp_original, DELTA_FRAC)
    epsilon_cl       = EPSILON_FRAC * abs(cl_target)

    airfoil_normals = initialize_normals()

    cl_base, cd_base  = call_patch(cp_original, alpha_case, airfoil_normals)
    baseline_cd_error = abs(cd_base - cd_target)

    print(f"\nTransonic SMC-DE (Mach 0.76) -- Beta Cp Blending + Adaptive Cost")
    print(f"  alpha            = {alpha_case} deg | transfer = {TRANSFER_MODE.upper()}-AVG | stencil = {STENCIL}")
    print(f"  Cp Update Rule   : cp_new = {BETA}*cp_old + {1.0 - BETA:.2f}*cp_latest  (every gen, every candidate)")
    print(f"  Phase 1 (Gen 1..{PHASE1_MIN_GENS}+) : J = CD_error (switch check active once gen >= {PHASE1_MIN_GENS})")
    print(f"  Check 1 (Strict) : CD_error < max(1% of Init Best CD_err, 1e-5) for {CONSEC_REQ} continuous gens")
    if use_relaxed_check:
        print(f"  Check 2 (Relaxed): CD_error < max({effective_rel_pct*100:.0f}% of Init Best CD_err, 5e-5) for {RELAXED_CONSEC_REQ} continuous gens")
        print(f"  Trigger Rule     : Switch to Phase 2 (J = {W_CD}*CD_err + {W_CL}*CL_err) + two-basin re-seed once gen >= {PHASE1_MIN_GENS} & EITHER triggers")
    else:
        print(f"  Check 2 (Relaxed): DISABLED (1% Strict Check ONLY)")
        print(f"  Trigger Rule     : Switch to Phase 2 (J = {W_CD}*CD_err + {W_CL}*CL_err) + two-basin re-seed once gen >= {PHASE1_MIN_GENS} & Check 1 triggers")
    print(f"  Total Generations: {MAX_GENERATIONS} (full fixed run, no early stop)")
    print(f"  N_CANDIDATES     = {N_CANDIDATES}  (Top {n_best} [{PCT_BEST*100:.0f}%] -> Maximum Crossover, block={SMC_BLOCK_SIZE})")
    print(f"  b1 (Cp bound)    = {DELTA_FRAC} | b2 (CL tol) = {EPSILON_FRAC}")
    print("=" * 102)
    print(f"Loaded {CP_DATA_PATH}: CL_target={cl_target:.6f} | "
          f"CD_exp={cd_exp:.6f} - SF={sf_drag:.8f} -> CD_target={cd_target:.8f}")
    print(f"epsilon_CL = {epsilon_cl:.6f} -> CL window [{cl_target - epsilon_cl:.6f}, {cl_target + epsilon_cl:.6f}]")

    print(f"\nBaseline (original Cp through patch):")
    print(f"  CL_integrated = {cl_base:.6f}   CL_target = {cl_target:.6f}   (CL_error = {abs(cl_base - cl_target):.6f})")
    print(f"  CD_integrated = {cd_base:.6f}   CD_target = {cd_target:.6f}   (Baseline CD_error = {baseline_cd_error:.6f})\n")

    print("Building CL-directed Control-Point initialization...")
    population = build_cl_directed_population(
        ctrl_original, ctrl_lb, ctrl_ub, cp_lb, cp_ub,
        alpha_case, cl_target, airfoil_normals
    )

    pop_cp_old = [
        control_points_to_cp(np.array(population[i]), cp_lb, cp_ub, stencil=STENCIL)
        for i in range(N_CANDIDATES)
    ]

    phase   = 1
    costs   = [np.inf] * N_CANDIDATES
    cd_errs = [np.inf] * N_CANDIDATES
    cl_errs = [np.inf] * N_CANDIDATES

    print("Evaluating initial Control-Point population...")
    for i in range(N_CANDIDATES):
        cl_int, cd_int = call_patch(pop_cp_old[i], alpha_case, airfoil_normals)
        cl_e  = abs(cl_int - cl_target)
        cd_e  = abs(cd_int - cd_target)
        cl_ok = (cl_e <= epsilon_cl)
        if cl_ok:
            costs[i]   = compute_cost(cd_e, cl_e, phase)
            cd_errs[i] = cd_e
            cl_errs[i] = cl_e

    valid_init = [i for i in range(N_CANDIDATES) if np.isfinite(costs[i])]
    if valid_init:
        best_idx             = min(valid_init, key=lambda idx: costs[idx])
        best_cost            = costs[best_idx]
        best_ctrl_solution   = population[best_idx][:]
        best_cp_solution     = pop_cp_old[best_idx].copy()
        init_best_cd_error   = cd_errs[best_idx]
        cd_threshold         = max(0.01 * init_best_cd_error, 1e-5)
        cd_relaxed_threshold = max(effective_rel_pct * init_best_cd_error, 5e-5) if use_relaxed_check else None
        if use_relaxed_check:
            print(f"  [Thresholds Set] Initial Best CD_error = {init_best_cd_error:.6f} (valid={len(valid_init)}/{N_CANDIDATES}) -> "
                  f"Check 1 (1%) = {cd_threshold:.8f} ({CONSEC_REQ} gens) | "
                  f"Check 2 ({effective_rel_pct*100:.0f}%) = {cd_relaxed_threshold:.8f} ({RELAXED_CONSEC_REQ} gens)")
        else:
            print(f"  [Thresholds Set] Initial Best CD_error = {init_best_cd_error:.6f} (valid={len(valid_init)}/{N_CANDIDATES}) -> "
                  f"Check 1 (1% ONLY) = {cd_threshold:.8f} ({CONSEC_REQ} gens)")
    else:
        print(f"WARNING: no CL-valid candidate in initial population (b1={DELTA_FRAC} may be tight for CL shift).")
        best_cost            = np.inf
        best_ctrl_solution   = population[0][:]
        best_cp_solution     = pop_cp_old[0].copy()
        init_best_cd_error   = None
        cd_threshold         = None
        cd_relaxed_threshold = None

    consec_below_strict  = 0
    consec_below_relaxed = 0
    switched_to_phase2   = False
    switch_gen           = None
    switch_reason        = None
    phase2_gens_elapsed  = 0

    gen_records = []
    total_fe    = N_CANDIDATES
    t_start     = time.time()

    for gen in range(1, MAX_GENERATIONS + 1):
        order   = np.argsort(np.array(costs))
        smc_set = set(order[:n_best].tolist())
        gen_fe  = 0

        for i in range(N_CANDIDATES):
            mutant   = generate_mutant(population, i, ctrl_lb, ctrl_ub)
            cp_old_i = pop_cp_old[i]

            if i in smc_set:
                trial, cp_new, c_val, cd_e, cl_e, cl_satisfied, fe_used = maximum_crossover_control_blended(
                    mutant, population[i], cp_old_i, alpha_case, cl_target, cd_target,
                    epsilon_cl, airfoil_normals, cp_lb, cp_ub, phase
                )
                gen_fe += fe_used
            else:
                cl_satisfied = False
                c_val  = np.inf
                cd_e   = np.inf
                cl_e   = np.inf
                trial  = None
                cp_new = None
                for _ in range(N_CL_RETRIES):
                    cand = uniform_crossover(mutant, population[i])
                    cc, ccd, ccl, cl_ok, _, _, cp_cand = evaluate_control_candidate_blended(
                        cand, cp_old_i, alpha_case, cl_target, cd_target,
                        epsilon_cl, airfoil_normals, cp_lb, cp_ub, phase
                    )
                    gen_fe += 1
                    if cl_ok:
                        cl_satisfied = True
                        c_val        = cc
                        cd_e         = ccd
                        cl_e         = ccl
                        trial        = cand
                        cp_new       = cp_cand
                        break

            if cl_satisfied and c_val < costs[i]:
                population[i] = trial
                pop_cp_old[i] = cp_new.copy()
                costs[i]      = c_val
                cd_errs[i]    = cd_e
                cl_errs[i]    = cl_e
                if c_val < best_cost:
                    best_cost          = c_val
                    best_ctrl_solution = trial[:]
                    best_cp_solution   = cp_new.copy()

        total_fe += gen_fe
        cl_valid_gen = [i for i in range(N_CANDIDATES) if np.isfinite(costs[i])]
        avg_cost_gen = float(np.mean([costs[i] for i in cl_valid_gen])) if cl_valid_gen else None
        avg_cd_error = float(np.mean([cd_errs[i] for i in cl_valid_gen])) if cl_valid_gen else None

        if np.isfinite(best_cost):
            cl_best, cd_best = call_patch(best_cp_solution, alpha_case, airfoil_normals)
            best_cd_err_curr = abs(cd_best - cd_target)
            best_cl_err_curr = abs(cl_best - cl_target)
            best_cost_curr   = compute_cost(best_cd_err_curr, best_cl_err_curr, phase)
        else:
            cl_best, cd_best = None, None
            best_cd_err_curr = np.inf
            best_cl_err_curr = np.inf
            best_cost_curr   = np.inf

        if cd_threshold is None and np.isfinite(best_cd_err_curr):
            init_best_cd_error   = best_cd_err_curr
            cd_threshold         = max(0.01 * init_best_cd_error, 1e-5)
            cd_relaxed_threshold = max(effective_rel_pct * init_best_cd_error, 5e-5) if use_relaxed_check else None

        below_strict  = (cd_threshold is not None) and np.isfinite(best_cd_err_curr) and (best_cd_err_curr < cd_threshold)
        below_relaxed = (
            use_relaxed_check
            and (cd_relaxed_threshold is not None)
            and np.isfinite(best_cd_err_curr)
            and (best_cd_err_curr < cd_relaxed_threshold)
        )

        if gen >= PHASE1_MIN_GENS:
            consec_below_strict  = (consec_below_strict + 1)  if below_strict  else 0
            consec_below_relaxed = (consec_below_relaxed + 1) if below_relaxed else 0

        if switched_to_phase2:
            phase2_gens_elapsed += 1

        elapsed  = time.time() - t_start
        best_str = f"{best_cost_curr:.6f}" if np.isfinite(best_cost_curr) else "no valid"
        cd_str   = f"{best_cd_err_curr:.6f}" if np.isfinite(best_cd_err_curr) else "N/A"
        cl_str   = f"{best_cl_err_curr:.6f} (CL={cl_best:.4f})" if cl_best is not None else "N/A"
        if not switched_to_phase2:
            streak_s = (
                f"chk1={consec_below_strict}/{CONSEC_REQ}|chk2={consec_below_relaxed}/{RELAXED_CONSEC_REQ}"
                if use_relaxed_check else
                f"chk1={consec_below_strict}/{CONSEC_REQ}"
            )
        else:
            streak_s = (
                f"P2_gen={phase2_gens_elapsed}|chk1={consec_below_strict}|chk2={consec_below_relaxed}/{RELAXED_CONSEC_REQ}"
                if use_relaxed_check else
                f"P2_gen={phase2_gens_elapsed}|chk1={consec_below_strict}/{CONSEC_REQ}"
            )

        print(f"  Gen {gen:4d}/{MAX_GENERATIONS} [P{phase}|beta={BETA:.2f}] | valid={len(cl_valid_gen):2d}/{N_CANDIDATES} | "
              f"Cost={best_str} | CD_err={cd_str} | CL_err={cl_str} | "
              f"{streak_s} | FEs={total_fe} | elapsed={elapsed:.1f}s")

        gen_records.append({
            "Generation":         gen,
            "Phase":              phase,
            "Beta":               BETA,
            "Valid_Count":        len(cl_valid_gen),
            "Best_Cost":          best_cost_curr if np.isfinite(best_cost_curr) else None,
            "Avg_Cost":           avg_cost_gen,
            "Best_CD_Error":      best_cd_err_curr if np.isfinite(best_cd_err_curr) else None,
            "Avg_CD_Error":       avg_cd_error,
            "Best_CL_Error":      best_cl_err_curr if np.isfinite(best_cl_err_curr) else None,
            "CD_integrated":      cd_best,
            "CL_integrated":      cl_best,
            "CD_target":          cd_target,
            "CL_target":          cl_target,
            "Baseline_CD_Error":  baseline_cd_error,
            "Init_Best_CD_Error": init_best_cd_error,
            "CD_1pct_Thresh":     cd_threshold,
            "CD_Relaxed_Thresh":  cd_relaxed_threshold,
            "Below_1pct_Flag":    int(below_strict),
            "Below_Relaxed_Flag": int(below_relaxed),
            "Check1_Streak":      consec_below_strict,
            "Check2_Streak":      consec_below_relaxed,
            "Cumulative_FE":      total_fe,
        })

        check1_triggered = (consec_below_strict >= CONSEC_REQ)
        check2_triggered = use_relaxed_check and (consec_below_relaxed >= RELAXED_CONSEC_REQ)

        if (not switched_to_phase2) and (gen >= PHASE1_MIN_GENS) and (check1_triggered or check2_triggered):
            switched_to_phase2 = True
            switch_gen         = gen
            phase              = 2
            switch_reason      = (
                f"Check 1 Strict (<{cd_threshold:.6f} [1% init] for {CONSEC_REQ} gens)"
                if check1_triggered else
                f"Check 2 Relaxed (<{cd_relaxed_threshold:.6f} [{effective_rel_pct*100:.0f}% init] for {RELAXED_CONSEC_REQ} gens)"
            )
            print("\n" + "=" * 102)
            print(f"  >>> TRIGGER ACTIVATED AT GENERATION {gen} [{switch_reason}] <<<")
            print(f"  >>> Two-basin Phase-2 re-seed & switch ALL {N_CANDIDATES} candidates to J = {W_CD}*CD_err + {W_CL}*CL_err <<<")

            (population, pop_cp_old, costs,
             cd_errs, cl_errs, switch_fe) = rediversify_two_basin_for_phase2(
                best_ctrl_solution, best_cp_solution,
                ctrl_original, ctrl_lb, ctrl_ub, cp_lb, cp_ub,
                alpha_case, cl_target, cd_target, epsilon_cl,
                airfoil_normals
            )
            total_fe += switch_fe

            valid_now = [i for i in range(N_CANDIDATES) if np.isfinite(costs[i])]
            if valid_now:
                b_new = min(valid_now, key=lambda idx: costs[idx])
                best_cost          = costs[b_new]
                best_ctrl_solution = population[b_new][:]
                best_cp_solution   = pop_cp_old[b_new].copy()
                print(f"  >>> Post-switch Valid = {len(valid_now)}/{N_CANDIDATES} | Best Cost = {best_cost:.6f} "
                      f"(CD_err={cd_errs[b_new]:.6f}, CL_err={cl_errs[b_new]:.6f}) <<<")
            print("=" * 102 + "\n")

    print(f"\nOptimization complete after all {MAX_GENERATIONS} generations. Total FEs: {total_fe} | Total time: {time.time() - t_start:.1f}s")

    cl_final, cd_final = call_patch(best_cp_solution, alpha_case, airfoil_normals)
    cd_err_final       = abs(cd_final - cd_target)
    cl_err_final       = abs(cl_final - cl_target)
    final_cost         = compute_cost(cd_err_final, cl_err_final, phase)

    print(f"\nFinal Summary (Transonic SMC-DE Adaptive Cost, alpha={alpha_case}, beta={BETA}, {TRANSFER_MODE}-avg):")
    print(f"  Switch Gen  : {switch_gen} [{switch_reason}] (Phase 2 gens run: {phase2_gens_elapsed})")
    print(f"  Init CD_err : {init_best_cd_error if init_best_cd_error is not None else float('nan'):.6f} | "
          f"Check 1 (1%): {cd_threshold if cd_threshold is not None else float('nan'):.8f}" +
          (f" | Check 2 ({effective_rel_pct*100:.0f}%): {cd_relaxed_threshold:.8f}" if use_relaxed_check and cd_relaxed_threshold is not None else " | Check 2: DISABLED"))
    print(f"  Blended Cp  : CD={cd_final:.6f}  CD_error={cd_err_final:.6f}  CL={cl_final:.6f}  CL_error={cl_err_final:.6f}")
    print(f"  Targets     : CD={cd_target:.6f}  CL={cl_target:.6f}")

    summary_result = {
        "Method":               f"Transonic SMC-DE Adaptive Cost {TRANSFER_MODE.capitalize()}-Avg (beta={BETA}, b1={DELTA_FRAC}, b2={EPSILON_FRAC}, n={STENCIL})",
        "Alpha":                alpha_case,
        "Transfer_Mode":        TRANSFER_MODE,
        "Beta":                 BETA,
        "b1_Delta_Frac":        DELTA_FRAC,
        "b2_Epsilon_Frac":      EPSILON_FRAC,
        "W_CD":                 W_CD,
        "W_CL":                 W_CL,
        "PCT_Best":             PCT_BEST,
        "SMC_Block_Size":       SMC_BLOCK_SIZE,
        "Stencil":              STENCIL,
        "Total_Gens_Run":       MAX_GENERATIONS,
        "Switch_Generation":    switch_gen,
        "Switch_Reason":        switch_reason,
        "Phase2_Gens_Run":      phase2_gens_elapsed,
        "Baseline_CD_Error":    baseline_cd_error,
        "Init_Best_CD_Error":   init_best_cd_error,
        "CD_1pct_Threshold":    cd_threshold,
        "CD_Relaxed_Threshold": cd_relaxed_threshold,
        "Total_FEs":            total_fe,
        "Final_Cost":           final_cost,
        "CD_final":             cd_final,
        "CD_error":             cd_err_final,
        "CL_final":             cl_final,
        "CL_error":             cl_err_final,
        "CD_target":            cd_target,
        "CL_target":            cl_target,
    }

    return (best_ctrl_solution, best_cp_solution, ctrl_original, cp_original,
            cl_target, cd_target, gen_records, summary_result,
            alpha_case, effective_rel_pct, switch_gen, switch_reason,
            cd_threshold, cd_relaxed_threshold)


def save_results(best_ctrl_solution, best_cp_solution, ctrl_original, cp_original,
                 cl_target, cd_target, gen_records, summary_result,
                 alpha_case, effective_rel_pct, switch_gen, switch_reason,
                 cd_threshold, cd_relaxed_threshold):
    alpha_str = str(alpha_case).replace(".", "p")
    beta_str  = str(BETA).replace(".", "p")
    b1_str    = str(DELTA_FRAC).replace(".", "p")
    b2_str    = str(EPSILON_FRAC).replace(".", "p")
    output_dir = (
        f"v0_smc_de_beta{beta_str}_adaptive_transonic_{alpha_str}_{TRANSFER_MODE}_avg_"
        f"b1_{b1_str}_b2_{b2_str}_n{STENCIL}_{MAX_GENERATIONS}gen_results"
    )
    os.makedirs(output_dir, exist_ok=True)

    cp_df = pd.DataFrame({
        "Point_Index":     np.arange(1, 902),
        "Cp_Original":     cp_original,
        "Ctrl_Original":   ctrl_original,
        "Ctrl_DE":         best_ctrl_solution,
        "Cp_DE_Blended":   best_cp_solution,
        "Delta_Ctrl":      np.array(best_ctrl_solution) - ctrl_original,
        "Delta_Cp":        np.array(best_cp_solution) - cp_original,
    })
    cp_path = os.path.join(output_dir, f"smc_de_beta_adaptive_cp_alpha_{alpha_str}.csv")
    cp_df.to_csv(cp_path, index=False)
    print(f"Cp & Control Points saved: {cp_path}")

    excel_path = os.path.join(
        output_dir, f"smc_de_beta_adaptive_convergence_alpha_{alpha_str}.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        pd.DataFrame(gen_records).to_excel(
            writer, sheet_name="Generation_Convergence", index=False)
        pd.DataFrame([summary_result]).to_excel(
            writer, sheet_name="Final_Result", index=False)

        config_rows = [
            ("METHOD",               "Transonic SMC-DE + Beta Cp Blending + Adaptive Cost (Initial-Error Anchored, Full Run)"),
            ("MACH",                 0.76),
            ("DATA_SOURCE",          CP_DATA_PATH),
            ("ALPHA_CASE",           alpha_case),
            ("TRANSFER_MODE",        TRANSFER_MODE),
            ("BETA",                 BETA),
            ("CP_UPDATE_RULE",       f"cp_new = {BETA}*cp_old + {1.0 - BETA:.4f}*cp_latest (every gen, every candidate)"),
            ("PHASE2_WEIGHTS",       f"J = {W_CD} * CD_error + {W_CL} * CL_error"),
            ("PCT_BEST",             PCT_BEST),
            ("SMC_MAX_ITER",         SMC_MAX_ITER),
            ("SMC_BLOCK_SIZE",       SMC_BLOCK_SIZE),
            ("STENCIL",              STENCIL),
            ("N_CANDIDATES",         N_CANDIDATES),
            ("N_CL_RETRIES",         N_CL_RETRIES),
            ("b1 (DELTA_FRAC)",      DELTA_FRAC),
            ("b2 (EPSILON_FRAC)",    EPSILON_FRAC),
            ("PHASE1_MIN_GENS",      PHASE1_MIN_GENS),
            ("CHECK1_STREAK_REQ",    CONSEC_REQ),
            ("CHECK2_PCT",           effective_rel_pct),
            ("CHECK2_STREAK_REQ",    RELAXED_CONSEC_REQ),
            ("SWITCH_GENERATION",    switch_gen),
            ("SWITCH_REASON",        switch_reason),
            ("CD_1PCT_THRESHOLD",    cd_threshold),
            ("CD_RELAXED_THRESHOLD", cd_relaxed_threshold),
            ("TOTAL_GENS_RUN",       MAX_GENERATIONS),
            ("CL_target",            cl_target),
            ("CD_target",            cd_target),
        ]
        pd.DataFrame(config_rows, columns=["Parameter", "Value"]).to_excel(
            writer, sheet_name="Run_Config", index=False)

    print(f"Convergence Excel saved: {excel_path}")


if __name__ == "__main__":
    alpha_case = parse_args()
    (best_ctrl_solution, best_cp_solution, ctrl_original, cp_original,
     cl_target, cd_target, gen_records, summary_result,
     alpha_case, effective_rel_pct, switch_gen, switch_reason,
     cd_threshold, cd_relaxed_threshold) = run_transonic_smc_de_adaptive(alpha_case)
    save_results(best_ctrl_solution, best_cp_solution, ctrl_original, cp_original,
                 cl_target, cd_target, gen_records, summary_result,
                 alpha_case, effective_rel_pct, switch_gen, switch_reason,
                 cd_threshold, cd_relaxed_threshold)