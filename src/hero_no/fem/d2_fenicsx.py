"""Independent FEniCSx solver for the D2 two-layer model (gate 5; Amendment B, Task B4).

Same physics as hero_no.d2.coupled (binary dusty-gas support, partial-pressure Butler-Volmer AFL,
galvanostatic), different discretization and coupling:
  - P2 Lagrange on quadrilateral meshes matching the coefficient grids (support n x n,
    AFL nza x n); DG0 coefficients taken cell by cell from the same arrays;
  - support: mixed (y, q) = (x_H2, p/P_ATM), DGM 2x2 flux system written in UFL;
  - coupling: Picard iteration between a support solve and an AFL solve (relaxed), with a
    secant update of eta_el carried across iterations so that int S dA = J W;
  - column currents j_col by exact cell integrals of S (DG0 test functions), passed to the
    support bottom as a DG0 coefficient (conservative); interface (y, q) passed to the AFL
    by interpolating the P2 trace at the shared P2 node abscissae.
Only physical constants and d_binary / d_knudsen are shared with the FV package.
Orientation: support row 0 and AFL row 0 are adjacent to the interface (z = 0, s = 0);
the channel/rib surface is z = Ls; the electrolyte is s = la. Rib covers x in [0, rib_frac W].
Requires dolfinx >= 0.8 (hero-fem env)."""
from __future__ import annotations

import numpy as np

from hero_no.d2 import physics as ph
from hero_no.fem import require_dolfinx

F2 = 2.0 * ph.F_FARADAY


def _mesh(nx, nz, Lx, Lz):
    from dolfinx import mesh
    from mpi4py import MPI
    msh = mesh.create_rectangle(MPI.COMM_WORLD, [np.array([0.0, 0.0]), np.array([Lx, Lz])],
                                [nx, nz], cell_type=mesh.CellType.quadrilateral)
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
    return msh


def _cell_index(msh, nx, nz, Lx, Lz):
    from dolfinx import cpp as _cpp
    tdim = msh.topology.dim
    nloc = msh.topology.index_map(tdim).size_local
    mid = _cpp.mesh.compute_midpoints(msh._cpp_object, tdim, np.arange(nloc, dtype=np.int32))
    j = np.clip((mid[:, 0] / Lx * nx).astype(int), 0, nx - 1)
    i = np.clip((mid[:, 1] / Lz * nz).astype(int), 0, nz - 1)
    return i, j


def _cell_dofs(V0, ncells):
    return np.asarray(V0.dofmap.list)[:ncells, 0]


def _dg0(msh, cells, idx):
    from dolfinx import fem
    V0 = fem.functionspace(msh, ("DG", 0))
    f = fem.Function(V0)
    i, j = idx
    f.x.array[_cell_dofs(V0, i.size)] = cells[i, j]      # DG0 dof of cell c (not assumed == c)
    f.x.scatter_forward()
    return f


def _eval_mixed(u, msh, pts):
    """Evaluate each component of a mixed Function (dolfinx 0.8 cannot eval mixed elements)."""
    n = u.function_space.num_sub_spaces
    return np.column_stack([_eval(u.sub(i).collapse(), msh, pts) for i in range(n)])


def _eval(fn, msh, pts):
    from dolfinx import geometry
    p3 = np.column_stack([pts, np.zeros(len(pts))]).astype(np.float64)
    bb = geometry.bb_tree(msh, msh.topology.dim)
    col = geometry.compute_colliding_cells(msh, geometry.compute_collisions_points(bb, p3), p3)
    cells = np.array([col.links(k)[0] for k in range(len(p3))], dtype=np.int32)
    return fn.eval(p3, cells).reshape(len(p3), -1)


def _direct_lu(newton) -> None:
    """MUMPS LU for the Newton linear systems (default GMRES/ILU stalls on these fine meshes)."""
    from petsc4py import PETSc
    ksp = newton.krylov_solver
    opts = PETSc.Options()
    pre = ksp.getOptionsPrefix()
    opts[f"{pre}ksp_type"] = "preonly"
    opts[f"{pre}pc_type"] = "lu"
    opts[f"{pre}pc_factor_mat_solver_type"] = "mumps"
    ksp.setFromOptions()


def solve_coupled_fe(eps_tau, sigma, istar, rib_frac, x_in, J, b_h, b_w, la, d_pore, T,
                     W=1e-3, Ls=0.5e-3, degree=2, omega=0.5, tol=1e-7, max_outer=400, verbose=False,
                     inner_galvanostatic=False):
    """eps_tau (n, n) support; sigma, istar (nza, n) AFL; returns fields at cell centres:
    x_s, p_s (n, n); eta (nza, n); x_int, p_int (n,) at the interface; eta_el; iters."""
    require_dolfinx()
    import basix
    import ufl
    from dolfinx import default_scalar_type, fem, mesh
    from dolfinx.fem.petsc import NonlinearProblem
    from dolfinx.nls.petsc import NewtonSolver
    from mpi4py import MPI

    nz, nx = eps_tau.shape
    nza = sigma.shape[0]
    RT = ph.R_GAS * T
    P = ph.P_ATM
    mu = ph.MU_GAS
    dKh0 = ph.d_knudsen(d_pore, T, ph.M_H2)
    dKw0 = ph.d_knudsen(d_pore, T, ph.M_H2O)
    dbin_T = ph.d_binary(T)                       # at P_ATM; D(T, p) = dbin_T * P / p

    # ---------------- support ----------------
    ms = _mesh(nx, nz, W, Ls)
    sidx = _cell_index(ms, nx, nz, W, Ls)
    et = _dg0(ms, eps_tau, sidx)
    jcol_s = _dg0(ms, np.zeros((nz, nx)), sidx)    # column current, used on the bottom facets
    sdofs = _cell_dofs(jcol_s.function_space, sidx[0].size)
    el = basix.ufl.element("Lagrange", ms.basix_cell(), degree)
    Vs = fem.functionspace(ms, basix.ufl.mixed_element([el, el]))
    u = fem.Function(Vs)
    y, q = ufl.split(u)
    vh, vw = ufl.TestFunctions(Vs)
    p = q * P
    gy, gp = ufl.grad(y), P * ufl.grad(q)
    DKh, DKw = et * dKh0, et * dKw0
    B0 = et * d_pore ** 2 / 32.0
    a = p / (et * dbin_T * P)
    Gh = -(p * gy + y * gp) / RT - y * p * B0 / (RT * mu * DKh) * gp
    Gw = -(-p * gy + (1.0 - y) * gp) / RT - (1.0 - y) * p * B0 / (RT * mu * DKw) * gp
    M11, M12 = a * (1.0 - y) + 1.0 / DKh, -a * y
    M21, M22 = -a * (1.0 - y), a * y + 1.0 / DKw
    det = M11 * M22 - M12 * M21
    Nh = (M22 * Gh - M12 * Gw) / det
    Nw = (-M21 * Gh + M11 * Gw) / det
    fdim = ms.topology.dim - 1
    bot = np.sort(mesh.locate_entities_boundary(ms, fdim, lambda X: np.isclose(X[1], 0.0)))
    ds_bot = ufl.Measure("ds", domain=ms, subdomain_data=mesh.meshtags(
        ms, fdim, bot, np.full(bot.size, 1, dtype=np.int32)))(1)
    g = jcol_s / F2
    Fs = RT * (ufl.inner(Nh, ufl.grad(vh)) + ufl.inner(Nw, ufl.grad(vw))) * ufl.dx \
        - RT * (g * vh - g * vw) * ds_bot
    top_ch = mesh.locate_entities_boundary(
        ms, fdim, lambda X: np.isclose(X[1], Ls) & (X[0] >= rib_frac * W - 1e-12 * W))
    bcs_s = []
    for k, val in ((0, x_in), (1, 1.0)):
        Vk, _ = Vs.sub(k).collapse()
        fk = fem.Function(Vk)
        fk.x.array[:] = val
        dofs = fem.locate_dofs_topological((Vs.sub(k), Vk), fdim, top_ch)
        bcs_s.append(fem.dirichletbc(fk, dofs, Vs.sub(k)))
    u.sub(0).interpolate(lambda X: np.full(X.shape[1], x_in))
    u.sub(1).interpolate(lambda X: np.full(X.shape[1], 1.0))
    u.x.scatter_forward()
    ns = NewtonSolver(MPI.COMM_WORLD, NonlinearProblem(Fs, u, bcs=bcs_s))
    ns.rtol, ns.atol, ns.max_it = 1e-8, 1e-13, 25   # incremental; Newton is quadratic, so error ~ (1e-8)^2; tighter stalls at LU round-off
    ns.convergence_criterion = "incremental"
    _direct_lu(ns)

    # ---------------- AFL ----------------
    ma = _mesh(nx, nza, W, la)
    aidx = _cell_index(ma, nx, nza, W, la)
    sig = _dg0(ma, sigma, aidx)
    ist = _dg0(ma, istar, aidx)
    Va = fem.functionspace(ma, ("Lagrange", degree))
    yi, qi = fem.Function(Va), fem.Function(Va)
    eta = fem.Function(Va)
    w = ufl.TestFunction(Va)
    eel_c = fem.Constant(ma, default_scalar_type(0.0))
    elec = mesh.locate_entities_boundary(ma, fdim, lambda X: np.isclose(X[1], la))
    bc_a = fem.dirichletbc(eel_c, fem.locate_dofs_topological(Va, fdim, elec), Va)
    S = ist * qi * ((yi / x_in) * ufl.exp(eta / b_h) - ((1.0 - yi) / (1.0 - x_in)) * ufl.exp(-eta / b_w))
    Fa = sig * ufl.inner(ufl.grad(eta), ufl.grad(w)) * ufl.dx + S * w * ufl.dx
    na = NewtonSolver(MPI.COMM_WORLD, NonlinearProblem(Fa, eta, bcs=[bc_a]))
    na.rtol, na.atol, na.max_it = 1e-8, 1e-13, 25
    na.convergence_criterion = "incremental"
    _direct_lu(na)
    I_form = fem.form(S * ufl.dx)
    Q0 = fem.functionspace(ma, ("DG", 0))
    cellS_form = fem.form(S * ufl.TestFunction(Q0) * ufl.dx)
    ai, aj = aidx

    xnodes = np.linspace(0.0, W, degree * nx + 1)        # P2 node abscissae of both meshes
    zero_line = np.column_stack([xnodes, np.zeros_like(xnodes)])

    def trace():
        v = _eval_mixed(u, ms, zero_line)
        return v[:, 0].copy(), v[:, 1].copy()

    def set_interface(yv, qv):
        yi.interpolate(lambda X: np.interp(X[0], xnodes, yv))
        qi.interpolate(lambda X: np.interp(X[0], xnodes, qv))

    def afl_solve(eel):
        eel_c.value = eel
        _, ok = na.solve(eta)
        if not ok:
            raise RuntimeError("AFL Newton did not converge")
        return MPI.COMM_WORLD.allreduce(fem.assemble_scalar(I_form), op=MPI.SUM)

    q0dofs = _cell_dofs(Q0, ai.size)

    def column_current():
        vals = fem.assemble_vector(cellS_form).array[q0dofs]     # int_cell S dA per AFL cell
        col = np.zeros(nx)
        np.add.at(col, aj, vals)
        return col / (W / nx)                            # A m^-2, facet average

    # initial state: interface at the channel composition, uniform-reaction eta_el guess
    yv, qv = np.full(xnodes.size, x_in), np.ones(xnodes.size)
    set_interface(yv, qv)
    from scipy.optimize import brentq
    k0 = float(np.mean(istar))
    eel = brentq(lambda e: la * k0 * (np.exp(e / b_h) - np.exp(-e / b_w)) - J, -1.0, 3.0)
    eta.x.array[:] = eel
    target = J * W
    I0 = afl_solve(eel)
    I1 = afl_solve(eel + 1e-3)
    slope = [(I1 - I0) / 1e-3, eel, I0]                  # dI/d eta_el, last (eta_el, I)
    nn = xnodes.size
    wts = np.r_[np.ones(2 * nn), np.full(1, np.sqrt(nn))]  # balance the single eta_el entry

    def G(x):
        """One partitioned sweep: AFL at (y, q, eta_el) -> column currents -> support -> new trace;
        secant update of eta_el toward the galvanostatic target."""
        yv, qv, e = x[:nn], x[nn:2 * nn], float(x[-1])
        set_interface(yv, qv)
        I = afl_solve(e)
        if abs(e - slope[1]) > 1e-12:
            slope[0] = (I - slope[2]) / (e - slope[1])
        slope[1], slope[2] = e, I
        if inner_galvanostatic:
            # strongly coupled cases: satisfy int S dA = J W at this interface state before the
            # support sweep (secant on eta_el), so the outer iteration only couples the interface
            for _ in range(30):
                if abs(I / target - 1.0) < 0.1 * tol:
                    break
                e = e - (I - target) / slope[0]
                I = afl_solve(e)
                slope[0] = (I - slope[2]) / (e - slope[1])
                slope[1], slope[2] = e, I
            else:
                raise RuntimeError("inner galvanostatic secant did not converge")
        jc = column_current() * (target / I)
        jcol_s.x.array[sdofs] = jc[sidx[1]]
        jcol_s.x.scatter_forward()
        _, ok = ns.solve(u)
        if not ok:
            raise RuntimeError("support Newton did not converge")
        y_new, q_new = trace()
        return np.r_[y_new, q_new, e if inner_galvanostatic else e - (I - target) / slope[0]], I

    # Anderson acceleration (Walker & Ni 2011, type II, memory m_aa) of the fixed point x = G(x)
    m_aa = 5
    x = np.r_[np.full(nn, x_in), np.ones(nn), eel]
    Xh, Fh = [], []
    it = 0
    good = None                                          # last state whose sweep converged
    n_fail = 0
    for it in range(1, max_outer + 1):
        try:
            g, I = G(x)
        except RuntimeError:
            # a sub-solve failed after an extrapolated step: restore the last good state, drop the
            # Anderson history and take a short damped step instead
            n_fail += 1
            if good is None or n_fail > 5:
                raise
            u.x.array[:], eta.x.array[:] = good[0], good[1]
            x = good[2] + 0.25 * good[3] / wts
            Xh, Fh = [], []
            if verbose:
                print(f"outer {it}: sub-solve failed, restored last good state (failure {n_fail})", flush=True)
            continue
        f = g - x
        good = (u.x.array.copy(), eta.x.array.copy(), x.copy(), f * wts)
        dy = float(np.max(np.abs(f[:nn])))
        dq = float(np.max(np.abs(f[nn:2 * nn])))
        de = abs(float(f[-1]))
        if verbose:
            import time as _t
            print(f"{_t.strftime('%H:%M:%S')} outer {it}: dy {dy:.2e} dq {dq:.2e} deta_el {de:.2e} "
                  f"I/JW-1 {I / target - 1:.2e}", flush=True)
        if dy < tol and dq < tol and de < tol and abs(I / target - 1.0) < tol:
            x = g
            break
        Xh.append(g.copy())
        Fh.append(f * wts)
        if len(Fh) > m_aa + 1:
            Xh.pop(0)
            Fh.pop(0)
        if len(Fh) == 1:
            x = x + omega * f
        else:
            dF = np.diff(np.array(Fh), axis=0).T
            dG = np.diff(np.array(Xh), axis=0).T
            gam = np.linalg.lstsq(dF, Fh[-1], rcond=None)[0]
            x = g - dG @ gam
        x[:nn] = np.clip(x[:nn], 1e-4, 1.0 - 1e-4)          # keep the extrapolated interface physical
        x[nn:2 * nn] = np.clip(x[nn:2 * nn], 0.5, 2.0)
    else:
        raise RuntimeError(f"coupling iteration did not converge in {max_outer} steps")
    eel = float(x[-1])

    xc = (np.arange(nx) + 0.5) * W / nx
    zc = (np.arange(nz) + 0.5) * Ls / nz
    sc = (np.arange(nza) + 0.5) * la / nza
    sup = _eval_mixed(u, ms, np.array([(x, z) for z in zc for x in xc]))
    afl = _eval(eta, ma, np.array([(x, s) for s in sc for x in xc]))
    face = _eval_mixed(u, ms, np.column_stack([xc, np.zeros(nx)]))
    return {"x_s": sup[:, 0].reshape(nz, nx), "p_s": sup[:, 1].reshape(nz, nx) * P,
            "eta": afl[:, 0].reshape(nza, nx), "x_int": face[:, 0], "p_int": face[:, 1] * P,
            "eta_el": float(eel), "iters": it}
