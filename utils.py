from petsc4py import PETSc
from mpi4py import MPI
import ufl
import numpy as np
from dolfinx import mesh, fem, io, nls, log, io
from dolfinx.fem.petsc import NonlinearProblem
import os
import scipy.optimize as opt


# function to calculate mesh size and return domain object
def compute_space_discretization(bottom_left_corner, top_right_corner, Pe, mu, b, T):
    # inputs : coordinates of bottom left and top right corner as np.ndarrays(2x1)
    #          mu -> diffusion coefficient
    #          b -> wind vector (as function of time and space with single input x=[x,y,t] )
    #                example : wind(x) returns [5* x[0], 2-x[2]] 
    #          T -> Total time to run
    #          Pe -> Peclet number to set
    #
    # outputs : nx,ny -> number of discretizations in x and y
    #           doamain -> mesh with uniform triangular finite elements, discrete enough such that Peclet Number <= Pe

    # compute max |b| over domain, by finding minimum of -b function
    bnds = ((bottom_left_corner[0], top_right_corner[0]), (bottom_left_corner[1], top_right_corner[1]), (0,T))
    def negative_norm(x):
        vec = b(x)
        return -1*np.sqrt(vec[0]**2 + vec[1]**2)
        
    res = opt.minimize(negative_norm, [0,0,T/2], method='Nelder-Mead', bounds=bnds)
    
    if res.success :
        b_max = -1*res.fun
    else: 
        raise Exception("Error in finding Maximum")
    # with Peclet Number =0.8, find h (longest side of finite element)
    h = 2*mu*Pe / b_max
    # setting equally sized finite elements h^2 = 2*(side_length)^2
    side_length = h / np.sqrt(2)

    # compute nx and ny
    nx, ny = (top_right_corner[0]-bottom_left_corner[0])/side_length , (top_right_corner[1]-bottom_left_corner[1])/side_length
    # round up
    nx, ny = int(np.round(nx+0.5)), int(np.round(nx+0.5))

    domain = mesh.create_rectangle(MPI.COMM_WORLD, [bottom_left_corner, top_right_corner], [nx, ny], cell_type=mesh.CellType.triangle)
    return nx, ny


# function to calculate time step and number of time steps
def compute_time_discretization(T, nx, ny, c, a, cfl):
    #
    # function computes time-discretization and number of time steps required keeping satisfying CFL condition
    #       (c * delta t/delta_x  <= 1)
    #
    # inputs : T -> Total time to run
    #          c -> wave speed
    #          nx -> number of discretizations in x / y (assuming square domain)
    #          side_length -> total length of domain
    #
    # outputs : dt -> time step
    #           num_steps -> number of time steps
    dx = 2*a / (nx+1)
    dt =  cfl * (dx/c)             
    num_steps = int(T // dt)
    return dt, num_steps

# class for wind object
class Wind:
    def __init__(self, wind_x, wind_y):
        # wind_x and wind_y are functions of (x,y,t). example, wind_x = lambda x : x[0]+x[1]+x[2]
        self.wind_x = wind_x
        self.wind_y = wind_y

def set_zero_boundary_conditions(domain, subspace):
    fdim = domain.topology.dim - 1
    boundary_facets = mesh.locate_entities_boundary(
        domain, fdim, lambda x: np.full(x.shape[1], True, dtype=bool)
    )
    dofs = fem.locate_dofs_topological(subspace, fdim, boundary_facets)
    bc = fem.dirichletbc(PETSc.ScalarType(0), dofs, subspace)
    return bc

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

def write_initial_conditions(u_n, fuel, xdmf, xdmf2):
    # function to write initial conditions for fire and fuel to the XDMF files
    # inputs: u_n and fuel are the fem.Function objects to which these ICs must be written
    # outputs: none
    xdmf.write_function(u_n, 0) # fire
    xdmf.close()    
    xdmf2.write_function(fuel, 0) # fuel
    xdmf2.close()

def setup_storage_vars(nx, ny, numsteps):
    # make np arrays to store the fem.Functions over the mesh for each time step
    fuel_global = np.zeros((nx+1, ny+1, numsteps+1))
    fire_global = np.zeros((nx+1, ny+1, numsteps+1))
    return fire_global, fuel_global

def setup_initial_conditons(u_n, fuel, fire_global, fuel_global, a, b, c, u_pc):
    # function to make the initial conditions for fire and fuel, and return np arrays
    # IC in fire : Gaussian of height b, centered in the lower left quadrant, with std.dev c
    # IC in fuel: randomly distributed between 0 and 1
    # 
    # inputs: a,b,c are parameters for the fire Gaussian
    # outputs: fire and fuel are np arrays of size [nx,ny,num_steps+1] showcasing the initial_conditions at [:,:,0]
    u_n.interpolate(lambda x: b*np.exp(-c*((x[0]+(a/2))**2 + (x[1]+(a/2))**2)))
    fire_global[:,:,0] = u_n.x.array.reshape(np.shape(fire_global[:,:,0]))

    size = np.shape(fuel_global[:,:,0])
    ########
    # trying to figure out b_0
    ########
    pre_fire_ic = np.random.uniform(low=0.0, high=1.0, size=size)
    fire_mask = ( fire_global[:,:,0] < u_pc) # mask of where H=0
    fuel_global[fire_mask,0] = pre_fire_ic[fire_mask] # set fuel=pre_fire_ic wherever initial fire is not already present, elsewehre 0.
    fuel.x.array[:] = fuel_global[:,:,0].flatten()

    return fire_global, fuel_global

def write_to_xdmf(fire_global, fuel_global, xdmf, xdmf2, V, num_steps, dt):
    fuel_temp = fem.Function(V)
    fire_temp = fem.Function(V)
    t = 0
    for i in range(num_steps):
        t += dt
        fire_temp.x.array[:] = fire_global[:,:,i+1].flatten()
        fuel_temp.x.array[:] = fuel_global[:,:,i+1].flatten()
        xdmf.write_function(fire_temp, t)
        xdmf2.write_function(fuel_temp, t)
    xdmf.close()
    xdmf2.close()




