"""
Crank-Nicolson finite-difference PDE solver for American options.

Solves the Black-Scholes PDE on a uniform grid in S with the American
early-exercise constraint applied at each time step (projection / penalty method).

Design notes:
- Uniform-in-S grid is a deliberate simplification.  A log-S grid would give
  better accuracy near the strike (smoother coefficients, fewer grid points
  needed), but the uniform grid is simpler and sufficient for benchmarking.
- Default S_max = 4*K is a heuristic adequate for ATM/ITM puts and most calls.
  For deep OTM calls (S0 << K) the upper boundary may need to be larger.
- Uses scipy.linalg.solve_banded for O(n) tridiagonal solves.
- Default grid: n_steps=1000, n_spots=500 gives good accuracy.
"""

import numpy as np
from scipy.linalg import solve_banded


def crank_nicolson_price(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_steps: int = 1000,
    n_spots: int = 500,
    S_max: float | None = None,
    option_type: str = "put",
) -> dict:
    """
    Price an American option via the Crank-Nicolson finite-difference method.

    Parameters
    ----------
    S0 : float
        Initial stock price.
    K : float
        Strike price.
    r : float
        Continuously compounded risk-free rate.
    sigma : float
        Annualised volatility.
    T : float
        Time to expiry in years.
    n_steps : int
        Number of time steps (default 1000).
    n_spots : int
        Number of spatial grid intervals; grid has n_spots+1 points
        S_j = j*dS for j = 0, ..., n_spots (default 500).
    S_max : float, optional
        Upper boundary for the S grid (default 4*K).
    option_type : str
        "put" or "call".

    Returns
    -------
    dict with keys:
        price : float
            Option value interpolated at S0.
        delta : float
            Central-difference delta at the grid point nearest S0.
        grid_prices : np.ndarray, shape (n_spots+1,)
            Option values across the full S grid at t = 0.
        exercise_boundary : np.ndarray, shape (n_steps,)
            At each time step (index 0 = first step from T toward 0), the
            grid S value where V transitions from intrinsic to above intrinsic.
            NaN where no early-exercise node was found.
    """
    if option_type not in ("put", "call"):
        raise ValueError(f"option_type must be 'put' or 'call', got {option_type!r}")

    if S_max is None:
        S_max = 4.0 * K  # heuristic; may need increasing for deep OTM calls

    dS = S_max / n_spots
    dt = T / n_steps

    # Grid: S_j = j * dS, j = 0, ..., n_spots
    S = np.arange(n_spots + 1) * dS  # shape (n_spots+1,)

    # Interior indices: j = 1, ..., n_spots-1
    j = np.arange(1, n_spots)  # shape (n_spots-1,)

    # PDE coefficients for the interior nodes (Crank-Nicolson)
    # Black-Scholes: dV/dt + 0.5*sigma^2*S^2 * d^2V/dS^2 + r*S*dV/dS - r*V = 0
    # Discretised on uniform grid with j = S_j / dS:
    #   a_j = 0.5 * (r*j - sigma^2*j^2)   (sub-diagonal, explicit & implicit)
    #   b_j = 1/dt + sigma^2*j^2 + r       (diagonal, implicit side)
    #   c_j = -0.5 * (r*j + sigma^2*j^2)   (super-diagonal, explicit & implicit)
    # The CN scheme averages the implicit and explicit operators.

    sig2 = sigma ** 2
    alpha = 0.5 * (r * j - sig2 * j ** 2)   # sub-diagonal coefficients
    beta  = sig2 * j ** 2 + r               # diagonal base (without 1/dt)
    gamma = -0.5 * (r * j + sig2 * j ** 2)  # super-diagonal coefficients

    # Implicit (LHS) tridiagonal matrix A — stored in banded form for solve_banded
    # solve_banded expects shape (3, n) with rows: [super, diag, sub]
    n_int = n_spots - 1  # number of interior nodes
    ab_A = np.zeros((3, n_int))
    ab_A[0, 1:]  = 0.5 * gamma[:-1]   # super-diagonal of A (offset by 1)
    ab_A[1, :]   = 1.0 / dt + 0.5 * beta   # diagonal of A
    ab_A[2, :-1] = 0.5 * alpha[1:]    # sub-diagonal of A (offset by 1)

    # Explicit (RHS) matrix B applied as a matrix-vector product each step.
    # B * V^{n+1}_int  (interior nodes only, then add boundary contributions)
    # B is tridiagonal with:
    #   sub: +0.5*alpha, diag: 1/dt - 0.5*beta, super: +0.5*gamma
    B_sub   =  -0.5 * alpha[1:]     # length n_int-1
    B_diag  =  1.0 / dt - 0.5 * beta   # length n_int
    B_super =  -0.5 * gamma[:-1]    # length n_int-1

    if option_type == "put":
        def intrinsic(S_arr):
            return np.maximum(K - S_arr, 0.0)
    else:
        def intrinsic(S_arr):
            return np.maximum(S_arr - K, 0.0)

    # Terminal condition
    V = intrinsic(S).copy()

    exercise_boundary = np.full(n_steps, np.nan)

    for n in range(n_steps):
        # Current time (counting backward from T)
        t_cur = T - n * dt  # time remaining at the START of this step

        # Boundary conditions at t_cur - dt (one step earlier in real time)
        t_next = t_cur - dt
        if option_type == "put":
            V0 = K * np.exp(-r * (T - t_next))    # V at S=0
            Vn = 0.0                                # V at S=S_max → 0
        else:
            V0 = 0.0                                # V at S=0 → 0
            Vn = S_max - K * np.exp(-r * (T - t_next))  # V at S=S_max

        V_int = V[1:n_spots]  # interior values, shape (n_int,)

        # RHS: B * V_int + boundary corrections
        rhs = np.empty(n_int)
        rhs[0]    = B_diag[0]  * V_int[0]  + B_super[0]  * V_int[1]
        rhs[1:-1] = B_sub[:-1] * V_int[:-2] + B_diag[1:-1] * V_int[1:-1] + B_super[1:] * V_int[2:]
        rhs[-1]   = B_sub[-1]  * V_int[-2] + B_diag[-1]  * V_int[-1]

        # Boundary contributions to the RHS
        # The boundary nodes couple into the first and last interior equations:
        # LHS side (implicit): -0.5*alpha[0]*V0 enters row 0
        #                      -0.5*gamma[-1]*Vn enters row -1
        # RHS side (explicit): +0.5*alpha[0]*V0 enters row 0
        #                      +0.5*gamma[-1]*Vn enters row -1
        # Total boundary correction = LHS_coeff * V0/Vn + RHS_coeff * V0/Vn
        rhs[0]  += -0.5 * alpha[0] * V[0]    + 0.5 * alpha[0] * V0
        rhs[-1] += -0.5 * gamma[-1] * V[n_spots] + 0.5 * gamma[-1] * Vn

        # Solve the tridiagonal system A * V_new_int = rhs
        V_new_int = solve_banded((1, 1), ab_A, rhs)

        # Assemble full grid
        V_new = np.empty(n_spots + 1)
        V_new[0]        = V0
        V_new[1:n_spots] = V_new_int
        V_new[n_spots]  = Vn

        # American constraint: apply early-exercise projection
        V_new = np.maximum(V_new, intrinsic(S))

        # Exercise boundary: transition point from intrinsic to above intrinsic
        h = intrinsic(S)
        at_intrinsic = V_new <= h + 1e-10
        if option_type == "put":
            # Exercise region is low S; boundary is highest S where V == intrinsic
            if np.any(at_intrinsic):
                exercise_boundary[n] = float(S[np.max(np.where(at_intrinsic))])
        else:
            # Exercise region is high S; boundary is lowest S where V == intrinsic
            if np.any(at_intrinsic[1:]):  # skip S=0 node
                exercise_boundary[n] = float(S[np.min(np.where(at_intrinsic[1:])) + 1])

        V = V_new

    # Interpolate price at S0
    j0 = int(S0 / dS)
    j0 = min(j0, n_spots - 1)
    w = (S0 - S[j0]) / dS
    price = float((1.0 - w) * V[j0] + w * V[j0 + 1])

    # Delta via central difference at the grid point nearest S0
    j_near = int(round(S0 / dS))
    j_near = max(1, min(j_near, n_spots - 1))
    delta = float((V[j_near + 1] - V[j_near - 1]) / (2.0 * dS))

    return {
        "price": price,
        "delta": delta,
        "grid_prices": V,
        "exercise_boundary": exercise_boundary,
    }
