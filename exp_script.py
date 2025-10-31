from petsc4py import PETSc
from mpi4py import MPI
import ufl
import numpy as np
from dolfinx import mesh, fem, io, nls, log, io
from dolfinx.fem.petsc import NonlinearProblem
import time
import os
import basix
from dolfinx.nls.petsc import NewtonSolver

# helper functions
class TimeObject:
    def __init__(self, t, domain):
        self.val = t
        self.domain = domain
        self.fem_const = fem.Constant(self.domain, PETSc.ScalarType(self.val))

    def update(self, dt):
        self.val += dt
        self.fem_const = fem.Constant(self.domain, PETSc.ScalarType(self.val))

def setup_xdmf_files(output_dir_name, fuel_dir_name, domain):
    # function to create the xdmf files for writing the main results and fuel results
    # inputs: file names, as strings
    #         domain object
    #
    # outputs: xdmf and xdmf2 objects, used to write to the main and fuel files respectively

    # main file
    output_dir = os.path.dirname(output_dir_name)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    elif (output_dir and os.path.exists(output_dir)):
        os.rmdir(output_dir)
        os.makedirs(output_dir)
    # Use the domain's communicator instead of COMM_SELF for consistency
    xdmf = io.XDMFFile(domain.comm, output_dir_name, "w")
    xdmf.write_mesh(domain)
    xdmf.close()

    # fuel file
    output_dir = os.path.dirname(fuel_dir_name)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    elif (output_dir and os.path.exists(output_dir)):
        os.rmdir(output_dir)
        os.makedirs(output_dir)
    # Use the domain's communicator instead of COMM_SELF for consistency
    xdmf2 = io.XDMFFile(domain.comm, fuel_dir_name, "w")
    xdmf2.write_mesh(domain)
    xdmf2.close()
    
    return xdmf, xdmf2


def setup_storage_vars(nx, ny, numsteps):
    # make np arrays to store the fem.Functions over the mesh for each time step
    fuel_global = np.zeros((nx+1, ny+1, numsteps+1))
    fire_global = np.zeros((nx+1, ny+1, numsteps+1))
    return fire_global, fuel_global


def smooth_step(u, u_pc, delta):
    """
        Cubic Hermite smooth step function:
        0                  if u <= u_pc - delta
        3t^2 - 2t^3        if |u - u_pc| < delta
        1                  if u >= u_pc + delta
        where t = (u - (u_pc - delta)) / (2*delta).
    """
    # normalised ramp parameter
    t = (u - (u_pc - delta)) / (2.0 * delta)

    # polynomial ramp
    ramp = 3*t**2 - 2*t**3

    # clip using UFL conditionals
    return ufl.conditional(ufl.lt(u, u_pc - delta), 0.0, ufl.conditional(ufl.gt(u, u_pc + delta), 1.0, ramp))

# main function to iteratively solve Non-Linear Problem
def solve(u_n, beta_n, args, utils):

    kappa, q, epsilon, alpha, u_pc, dt, bc, num_steps, size = args
    xdmf, xdmf2, domain, mixed_space, fire_global, fuel_global  = utils

    # Test functions and unknown
    V0 = mixed_space.sub(0).collapse()[0]
    V1 = mixed_space.sub(1).collapse()[0]

    v_, w_ = ufl.TestFunctions(mixed_space)
    U = fem.Function(mixed_space)          # unknown solution
    u_, beta_ = ufl.split(U)

    t = TimeObject(0.0 , domain) 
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

   # write functions to np arrays
    print(np.shape(U_prev.sub(0).collapse().x.array))
    fire_global[:,:,0] =  U_prev.sub(0).collapse().x.array.reshape(301,301)
    fuel_global[:,:,0] = U_prev.sub(1).collapse().x.array.reshape(301,301)


    # inside residuals, use:
    u_prev_fn, beta_prev_fn = U_prev.split()
    # print('starting var forms')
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
    # print("u max, min, mean:", u_sol.x.array.max(), u_sol.x.array.min(), u_sol.x.array.mean())
    # print("beta max, min, mean:", beta_sol.x.array.max(), beta_sol.x.array.min(), beta_sol.x.array.mean())

     # V0: DG0 space
    # print(type(domain))
    V0 = fem.functionspace(domain, ("DG", 0))
    H_dg = fem.Function(V0)
    u_dg = fem.Function(V0)

    # print('starting loop')
    for i in range(num_steps):
        t.update(dt)

        # print("timestep", i)

        # Create nonlinear problem and Newton solver
        problem = NonlinearProblem(F, U, bcs=[bc])
        #print('problem created')
        solver = NewtonSolver(MPI.COMM_WORLD, problem)
        #print('solver created')
        solver.convergence_criterion = "incremental"
        # use np.finfo(float) instead of undefined default_real_type
        solver.rtol = np.sqrt(np.finfo(float).eps) * 1e-2
        solver.report = False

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
        opts[f"{option_prefix}converged_reason"] = None
        opts[f"{option_prefix}snes_monitor"] = None
        opts[f"{option_prefix}snes_converged_reason"] = None

        ksp.setFromOptions()

        # print('solver set')
        # ---
        try:
            solver.solve(U)  # this updates U in-place
            # print("solved")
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

        '''if (i%10==0):
            xdmf.write_function(u_sol, t.val)
            xdmf2.write_function(beta_sol, t.val)'''
         # write functions to np arrays
        fire_global[:,:,i+1] =  U_prev.sub(0).collapse().x.array.reshape(301,301)
        fuel_global[:,:,i+1] = U_prev.sub(1).collapse().x.array.reshape(301,301)
            
        '''u_arr = U.sub(0).x.array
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
        frac_preburn = n_preburn / H_arr.size '''

       # print("H min/max:", H_arr.min(), H_arr.max())
       ## print("u min/max:", u_arr.min(), u_arr.max())
       # print("beta min/max", beta_arr.min(), beta_arr.max())
      #  print("preburn cells:", n_preburn, "preburn fraction:", frac_preburn)

        #print("timestep done:", i)

    t2 = time.time()
    return fuel_global, fire_global, (t2 - t1)


#import utils
#import solver

# define parameters
a = 40  # domain size
b = 6 # height of initial gaussian 
c = 5e-2 # stdev of initial gaussian
kappa = 0.1 # diffusion coefficient
Pe = 1.0 # Desired Peclet Number (to compute mesh size, always <1)
cfl = 1.0
alpha = 1e-3  # reaction term
q = 1 # constant in the beta-term, equal to q/epsilon where q=1
epsilon = 0.3 # constant in the reaction term
u_pc = 3 # limit in the step-function
t = 0  # Start time
T = 5  # End time

main_dirname = 'second_orde_fire.xdmf'
fuel_dirname = 'second_order_fuel.xdmf'

# setup 
# compute domain and time-step size, define wind
bottom_left = np.array([-a,-a])
top_right = np.array([a,a])

# temporary 
# nx, ny = compute_space_discretization(bottom_left, top_right, Pe, kappa, wind_temp, T)
nx, ny = 300, 300
domain = mesh.create_rectangle(MPI.COMM_WORLD, [bottom_left, top_right], [nx, ny], mesh.CellType.triangle)

wave_speed = 1
# temporary
# dt, num_steps = compute_time_discretization(T, nx, ny, wave_speed, a, cfl)
dt, num_steps = 0.01, 2
print(f'num steps:{num_steps}, dt:{dt}')
print(f"nx: {nx}, size {a/nx}")

# make 2nd order mixed functional space
def initialize_space(domain):
    # function to initialize 1st order elements, mixed_element and mixed_space
    el_u = basix.ufl.element("Lagrange", domain.basix_cell(), 1)
    el_beta = basix.ufl.element("Lagrange", domain.basix_cell(), 1)
    el_mixed = basix.ufl.mixed_element([el_u, el_u])

    mixed_space = fem.functionspace(domain, el_mixed)
    return [el_u, el_beta, el_mixed, mixed_space]

el_u, el_beta, el_mixed, mixed_space = initialize_space(domain)

# setting dirichlet bcs
def set_bcs(domain, mixed_space):
    # function to initialize dirichlet bcs 
    w_D = fem.Function(mixed_space)
    w_D.x.array[:] = 0.0
    fdim = domain.topology.dim - 1
    boundary_facets = mesh.locate_entities_boundary(domain, fdim, lambda x: np.full(x.shape[1], True, dtype=bool))

    wh = fem.Function(mixed_space)
    dofs = fem.locate_dofs_topological(mixed_space, fdim, boundary_facets)
    bc = fem.dirichletbc(w_D, dofs)
    bc.set(wh.x.array)
    wh.x.scatter_forward()

    return [bc, w_D,wh]

bc, wd,wh = set_bcs(domain, mixed_space)


size = 2*a/(nx+1)

# setup ICs
u_n = 0
beta_n = 0
xdmf, xdmf2 = setup_xdmf_files(main_dirname, fuel_dirname, domain)
fire_global, fuel_global = setup_storage_vars(nx, ny, num_steps)

args = [kappa, q, epsilon, alpha, u_pc, dt, bc, num_steps, size]
utils = [xdmf, xdmf2, domain, mixed_space, fire_global, fuel_global]

fire_global, fuel_global, time_to_run = solve(u_n, beta_n, args, utils)

np.save("global_fuel_np.npy", fuel_global)
np.save("global_fire_np.npy", fire_global)

print(f"time to run = {time_to_run}")















