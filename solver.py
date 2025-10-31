from petsc4py import PETSc
from mpi4py import MPI
import ufl
import numpy as np
from dolfinx import mesh, fem, io, nls, log, io
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
import time
from dolfinx.nls.petsc import NewtonSolver

import solver_utils 

    
# function to iteratively solve Non-Linear Problem
def solve(u_n, beta_n, args, utils):


    kappa, q, epsilon, alpha, u_pc, wind, dt, bc, num_steps, size = args
    xdmf, xdmf2, domain, mixed_space, fire_global, fuel_global = utils

    # Test functions and unknown
    V0 = mixed_space.sub(0).collapse()[0]
    V1 = mixed_space.sub(1).collapse()[0]

    v_, w_ = ufl.TestFunctions(mixed_space)
    U = fem.Function(mixed_space)          # unknown solution
    u_, beta_ = ufl.split(U)

    t = solver_utils.TimeObject(0.0 , domain) 
    # Wind = solver_utils.setup_wind_vector(V0)

    # previous timestep function
    U_prev = fem.Function(mixed_space)
    a, b, c = 20, 6, 5e-2
    def ic_func_u(x):
        y = 6 * np.exp( -5e-2* ((x[0]+10)**2 + (x[1]+10)**2))
        return y

    def ic_func_beta(x):
        # x has shape (gdim, npoints)
        npoints = x.shape[1]
        return np.random.uniform(0.0, 1.0, size=npoints)

    U_prev.sub(0).interpolate(ic_func_u)
    U_prev.sub(1).interpolate(ic_func_beta)
   # U_prev.sub(1).x.array[:] = np.random.uniform(0,1,U_prev.sub(1).x.array.shape)

    # inside residuals, use:
    u_prev_fn, beta_prev_fn = U_prev.split()
    print('starting var forms')
    # Residual forms (ensure everything is UFL and integrated)
    
    '''# H = solver_utils.generate_H(size, domain, u_, u_pc)
    H = 0.5 * (1 + ufl.tanh( (u_ - u_pc_const) / (delta) ) )
    # H = ufl.conditional(ufl.gt(u_, u_pc_const), 1.0, 0.0) '''

    # alternative step function
    u_pc_const = fem.Constant(domain, PETSc.ScalarType(u_pc))
    delta_const = fem.Constant(domain, PETSc.ScalarType(0.05))
    H = smooth_step(u_, u_pc_const, delta_const)

    


    dt_const = fem.Constant(domain, PETSc.ScalarType(dt))
    epsilon_const = fem.Constant(domain, PETSc.ScalarType(epsilon))
    q_const = fem.Constant(domain, PETSc.ScalarType(q))
    kappa_const = fem.Constant(domain, PETSc.ScalarType(kappa))
    alpha_const = fem.Constant(domain, PETSc.ScalarType(alpha))

    u_term = u_ / (1 + epsilon_const * u_)

    F1 = ((-H * (epsilon_const / q_const) * ufl.exp(u_term) * beta_) * dt_const * v_
            - beta_ * v_
            + beta_prev_fn * v_) * ufl.dx

    val_c = fem.Constant(domain, PETSc.ScalarType(float(np.sqrt(2)/2)))
    wind_vec = ufl.as_vector([val_c, val_c])

    F2 = ((kappa_const * ufl.dot(ufl.grad(u_), ufl.grad(w_))
           + w_ * ufl.dot(wind_vec, ufl.grad(u_))
           - H * beta_ * ufl.exp(u_term) * w_
           + alpha_const * u_ * w_) * dt_const
          + u_ * w_ - u_prev_fn * w_) * ufl.dx
    
    # build a SUPG stabilization term
    wind_speed = 1
    h = size
    tau = 1.0 / ( (2.0 / dt_const)
                            + (2.0 * wind_speed / h)
                            + (4.0 * kappa_const / (h**2)) )
    r_u = (u_ - u_prev_fn)/dt_const + ufl.dot(wind_vec, ufl.grad(u_)) - H * beta_ * ufl.exp(u_term) + alpha_const * u_
    F_supg = tau * ufl.dot(wind_vec, ufl.grad(w_)) * r_u * ufl.dx

    F = F1 + F2 # + F_supg

    t1 = time.time()

    u_sol   = fem.Function(V0)
    beta_sol = fem.Function(V1)

    # testing IC and writign to XDMF
    u_sol = U_prev.sub(0).collapse()
    beta_sol = U_prev.sub(1).collapse()
    xdmf.write_function(u_sol, t.val)
    xdmf2.write_function(beta_sol, t.val)
    print("u max, min, mean:", u_sol.x.array.max(), u_sol.x.array.min(), u_sol.x.array.mean())
    print("beta max, min, mean:", beta_sol.x.array.max(), beta_sol.x.array.min(), beta_sol.x.array.mean())

     # V0: DG0 space
    print(type(domain))
    V0 = fem.functionspace(domain, ("DG", 0))
    H_dg = fem.Function(V0)
    u_dg = fem.Function(V0)

    print('starting loop')
    for i in range(num_steps):
        t.update(dt)

        print("timestep", i)

        # Create nonlinear problem and Newton solver
        problem = NonlinearProblem(F, U, bcs=[bc])
        #print('problem created')
        solver = NewtonSolver(MPI.COMM_WORLD, problem)
        #print('solver created')
        solver.convergence_criterion = "incremental"
        # use np.finfo(float) instead of undefined default_real_type
        solver.rtol = np.sqrt(np.finfo(float).eps) * 1e-2

        # configure linear solver (PETSc) used in Newton

        ksp = solver.krylov_solver
        opts = PETSc.Options()
        option_prefix = ksp.getOptionsPrefix()
        opts[f"{option_prefix}ksp_type"] = "preonly"
        opts[f"{option_prefix}pc_type"] = "lu"
        sys = PETSc.Sys()
        if sys.hasExternalPackage("superlu_dist"):
            opts[f"{option_prefix}pc_factor_mat_solver_type"] = "superlu_dist"
        elif sys.hasExternalPackage("mumps"):
            opts[f"{option_prefix}pc_factor_mat_solver_type"] = "mumps"
        opts[f"{option_prefix}ksp_monitor"] = None
        opts[f"{option_prefix}ksp_converged_reason"] = None

        ksp.setFromOptions()

        print('solver set')
        # ---
        try:
            solver.solve(U)  # this updates U in-place
            print("solved")
        except Exception as e:
            print("Newton solver failed at timestep", i)
            raise e
        u_sol = U.sub(0).collapse()
        beta_sol = U.sub(1).collapse()

        # clip beta to be between 0 and 1 ===> dont clip for now.
       # beta_sol.x.array[:] = np.clip(beta_sol.x.array, 0.0, 1.0)
        #U.x.scatter_forward()

        # -----

        # extract u and beta from solved U
        # look at this splitting function -> likely is extracting different things
        # can use u_ and w_ directly to write ?? No--> look at this error.

        # update u_n and write out
        # After Newton solve, U holds the new solution
        U_prev.sub(0).x.array[:] = U.sub(0).x.array
        U_prev.sub(1).x.array[:] = U.sub(1).x.array
        U_prev.x.scatter_forward()

        if (i%10==0):
            xdmf.write_function(u_sol, t.val)
            xdmf2.write_function(beta_sol, t.val)
            
        u_arr = U.sub(0).x.array
        beta_arr = U.sub(1).x.array

        # interpolate/project: ### not necessary.
        H_dg.interpolate(fem.Expression(H, V0.element.interpolation_points()))
        u_dg.interpolate(fem.Expression(u_, V0.element.interpolation_points()))

        H_arr = H_dg.x.array.copy()
        u_arr = u_dg.x.array.copy()
        u_pc_val = float(u_pc_const.value)  # your u_pc constant
        tol = 1e-6

        mask_preburn = (H_arr > 1e-6) & (u_arr < u_pc_val - 0.07)   # 0.05 tuning
        n_preburn = np.count_nonzero(mask_preburn)
        frac_preburn = n_preburn / H_arr.size

        print("H min/max:", H_arr.min(), H_arr.max())
        print("u min/max:", u_arr.min(), u_arr.max())
        print("beta min/max", beta_arr.min(), beta_arr.max())
        print("preburn cells:", n_preburn, "preburn fraction:", frac_preburn)

        #print("timestep done:", i)

    t2 = time.time()
    return fire_global, fuel_global, (t2 - t1)





def newton_solve(F, U, domain, V, bc, max_iters=25):

    print("Entering Newton solver", flush=True)
    
    # define resudiaul and Jacobian matrices and iteration independent structures
    jacobian, A = solver_utils.calculate_jacobian(F, U)
    residual, L = solver_utils.calculate_residual(F, U)

    # Solve in place
    iters = 0
    solver = PETSc.KSP().create(domain.comm)
    # set solver type and preconditioner for fast solving
    solver.setType("gmres")  
    pc = solver.getPC() # Preconditioner setup
    pc.setType("hypre")
 
    while iters < max_iters:
        du = fem.Function(V)
        # Assemble Jacobian and residual
        with L.localForm() as loc_L:
            loc_L.set(0)
        A.zeroEntries()
        fem.petsc.assemble_matrix(A, jacobian, bcs=[bc])
        A.assemble()
        solver.setOperators(A)
        fem.petsc.assemble_vector(L, residual)
        L.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        L.scale(-1) # Scale residual by -1

        # Compute b - J(u_D-u_(i-1))
        fem.petsc.apply_lifting(L, [jacobian], [[bc]], x0=[U.x.petsc_vec], alpha=1)
        # Set du|_bc = u_{i-1}-u_D
        fem.petsc.set_bc(L, [bc], U.x.petsc_vec, 1.0)
        L.ghostUpdate(addv=PETSc.InsertMode.INSERT_VALUES, mode=PETSc.ScatterMode.FORWARD)

        # Solve linear problem
        solver.solve(L, du.x.petsc_vec)
        du.x.scatter_forward()
        # Update u_{i+1} = u_i + delta u_i
        U.x.array[:] += du.x.array
        U.x.scatter_forward()
        iters += 1

        # Compute norm of update
        correction_norm = du.x.petsc_vec.norm(0)
        if correction_norm < 1e-10:
             break
        print(f"Iteration {iters}: Correction norm {correction_norm}")


