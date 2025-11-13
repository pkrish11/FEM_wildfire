from wildfire import wildfire
import numpy as np
import matplotlib.pyplot as plt
from wildfire.utils import plots

# functions
''' 
    run simulation for a given set of parameters, wind fuel u_pc and initial fire.
'''
def run_sim(model_params, time_and_space_params, u0, b0, V, upc_arr):
        ### PARAMETERS ###
    kappa, eps, alp, q = model_params
    x_min, x_max, y_min, y_max, t_min, t_max, Nx, Ny, Nt = time_and_space_params
    # Numerical #
    # Default params
    space_method = 'FD'
    acc = 2
    sparse = False
    # Time
    time_method = 'RK4'
    last = False

    # Define Physical parameters for the model
    
    physical_parameters = {    
        'kap': kappa, # diffusion coefficient
        'eps': eps, # inverse of activation energy
        'upc': upc_arr, # u phase change
        'q': q, # reaction heat
        'alp': alp, # natural convection,
        # Domain
        'x_lim': (x_min, x_max), # x-axis domain 
        'y_lim': (y_min, y_max), # y-axis domain
        't_lim': (t_min, t_max) # time domain
    }

    wildfire_ = wildfire.Fire(**physical_parameters)
    # change last=False to get full series.
    t, X, Y, U, B = wildfire_.solvePDE(Nx, Ny, Nt, u0, b0, V, space_method, time_method, last=last, acc=acc, sparse=sparse)

    return t, X, Y, U, B

'''
    extract the DOFs that are burnt from a particular simulation output
'''
def extract_burnt_dofs(B, time_and_space_params, times_to_extract):
    x_min, x_max, y_min, y_max, t_min, t_max, Nx, Ny, Nt = time_and_space_params
    t_per_step = t_max / Nt 
    time_steps_to_extract = np.round((times_to_extract / t_per_step)) # round the time inputs to exact integers to use as indexes

    burnt_areas = (B[time_steps_to_extract.astype(int), :, :] <= 1e-3)
    
    return burnt_areas, (time_steps_to_extract)*(t_max/Nt)

'''
    generate varying wind and position lambda functions, given some mean and standard deviation and basic structure.
'''
def generate_wind_functions(mean, std, num_returns, structure):
    if structure=="constant":   
        wind_dirs = (np.random.randn(num_returns) * std) + mean
        wind_funcs = [lambda x,y,t: (np.cos(direction)+x*0, np.sin(direction)+x*0) for direction in wind_dirs]
    
    return wind_dirs, wind_funcs

def generate_pos_functions(std, num_returns, structure):
    if structure=="gaussian":
        a, c = 6, -5e-2
        perturbations = np.random.rand(num_returns, 2) * std
        pos_funcs = [
            lambda x, y, dx=dx, dy=dy: a * np.exp(c * ((x - (10 + dx))**2 + (y - (10 + dy))**2))
            for dx, dy in perturbations
        ]

        return perturbations, pos_funcs
    
'''
    run several trials for varying either wind or position, return burnt DOFs at each trial
'''
def run_trials(model_params, time_and_space_params, u0, b0, V, u_pc, times_to_extract, num_trials, vary_wind, vary_position, save):
    # vary_wind and vary_positon have structure [Boolean , structure]
    # save also has structure [Boolean, directory_name]
    Nx, Ny = time_and_space_params[-3] , time_and_space_params[-2] 
    result = np.zeros((num_trials, len(times_to_extract), Nx, Ny))
    variable_varied = 0

    if vary_wind[0]:
        mean, std = vary_wind[2],  vary_wind[3]
        wind_dirs, wind_funcs = generate_wind_functions(mean, std, num_trials, vary_wind[1])
        for (idx, wind_func )in enumerate(wind_funcs):
            t, X, Y, U, B = run_sim(model_params, time_and_space_params, u0, b0, wind_func, u_pc)
            burnt_area, times_extracted = extract_burnt_dofs(B, time_and_space_params, times_to_extract)
            result[idx , : , : , :] = burnt_area
            if idx==1:
                plt.imshow(B[-1,:,:], origin="lower")
        variable_varied = wind_dirs
    
    elif vary_position[0]:
        mean, std = vary_position[2],  vary_position[3]
        pos_perturbations, pos_funcs = generate_pos_functions(std, num_trials, vary_position[1])
        for (idx, pos_func) in enumerate(pos_funcs):
            t, X, Y, U, B = run_sim(model_params, time_and_space_params, pos_func, b0, V, u_pc)
            burnt_area, times_extracted = extract_burnt_dofs(B, time_and_space_params, times_to_extract)
            result[idx , : , : , :] = burnt_area
        variable_varied = pos_perturbations
    else:
        raise ValueError("Neither vary_wind nor vary_position set to True.")
    
    if (save[0] and (vary_wind[0] or vary_position[0])):
        np.save(save[1], result)
        np.save(save[2], variable_varied)
        np.save(save[3], times_extracted)
    
    return result, variable_varied, times_extracted

'''
    compute probability of being burnt at each DOF from the results of all trials
'''
def compute_probabilities(grid_dim, result, time_and_space_params):

    print("haha")
    # for now, grid dims must be exactly compatible with (nx,ny) mesh size
    num_trials, num_times, Nx, Ny = np.shape(result)
    x_max, y_max = time_and_space_params[1], time_and_space_params[3]

    # do probabilistic mapping per dofs
    # sum booleans across axis 1, so that output is [num_times , Nx , Ny]
    sum_per_dof = np.sum(result.astype(float), axis=0) # get how many times each dof burns

    # make grid
    factor_x , factor_y = int(Nx/grid_dim[0]), int(Ny/grid_dim[1])
    risk_index = sum_per_dof.reshape(num_times, grid_dim[0], factor_x, grid_dim[1], factor_y).sum(axis=(2,4)) # reshape and sum

    # choice of counting risk index -> divide the sum in each grid block by (num_trials * number of difs per grid block)
    risk_index = risk_index / (num_trials*factor_x * factor_y)

    return risk_index

'''
    plot (and save) the probabilisitc risk index map
'''
def plot_heatmaps_over_time(data, times_extracted, save, cmap='viridis', show_grid=True):
   
    assert data.ndim == 3, "data must be 3D (time, Nx, Ny)"
    n_times = data.shape[0]
    vmin, vmax = np.nanmin(data[:, 1:-1, 1:-1]), np.nanmax(data[:, 1:-1, 1:-1])

    # Create subplots (try to make it roughly square layout)
    ncols = int(np.ceil(np.sqrt(n_times)))
    nrows = int(np.ceil(n_times / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10,5))
    axes = np.atleast_2d(axes)

    # Plot each time slice
    for idx in range(n_times):
        ax = axes.flat[idx]
        cur_data = data[idx][1:-1, 1:-1]
        im = ax.imshow(cur_data, cmap=cmap, vmin=vmin, vmax=vmax, origin='lower')

        if show_grid:
            ax.set_xticks(np.arange(-0.5, cur_data.shape[1], 1), minor=True)
            ax.set_yticks(np.arange(-0.5, cur_data.shape[0], 1), minor=True)
            ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.3, alpha=0.5)

        # ax.set_title(f"Risk Index for time {times_extracted[idx]}")
        ax.axis('off')

    # Hide any unused subplots
    for ax in axes.flat[n_times:]:
        ax.set_visible(False)

    # Add a single colorbar
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, pad=0.02)
    cbar.set_label("Risk Index")

    plt.tight_layout()
    plt.show()
    
    if save[0]:
        fig.savefig(save[1], )


'''Simple rural toy example, with "Assnesio Fergaut" parameters '''

# functions used for default space, wind, initial fuel and u_pc

def simple_rural(x,y):
# define grass to be beta in Normal(0.25, 0.05) and trees to be beta in Normal(0.75,0.1)
# trees are on left third of the domain, followed by grass and 3 structures on the grassy patch
    np.random.seed(666)
    a,b = np.shape(x)
    b_grass = lambda x, y: np.round(0.05*np.random.randn(a,b) + 0.25, decimals=2)
    B_grass = b_grass(x, y)

    b_trees = lambda x, y: np.round(0.1*np.random.randn(a,b) + 0.75, decimals=2)
    B_trees = b_trees(x,y)

    x_rows, x_cols = x.shape
    y_rows, y_cols = y.shape

    B_grass[:,:(x_cols//3)] = B_trees[:,:(x_cols//3)] # update left third of the domain with trees

    # pick structure size, to be squares of side length 1/8th domain width 
    house_size = x_cols//8 
    B_house = np.ones((house_size, house_size)) * 0.9

    for i in range(3): # make 3 houses
        # random positions
        #col = np.random.randint(low=(x_cols//3), high=x_cols-house_size) 
        #row = np.random.randint(low=(i*(x_cols//3)), high=((i+1)*(x_cols//3))-house_size) # each house is in 1 3rd of the total height

        # structured position
        col = 43 + (20*i)
        row = 30
        # row,col idx is the bottom-left corner of each house
        test = B_grass[row:(row+house_size), col:(col+house_size)]

        B_grass[row:(row+house_size), col:(col+house_size)] = B_house[:,:]

    # boundary conditions
    B_grass[0,:] = np.zeros(x_cols)
    B_grass[-1,:] = np.zeros(x_cols)
    B_grass[:,0] = np.zeros(y_rows)
    B_grass[:,-1] = np.zeros(y_rows)

    return B_grass

# function to make a u_pc array according to the fuel distribuution
def make_upc(b_func, x_max, y_max, Nx, Ny, grass, trees, house):
    x_range, y_range = np.linspace(0,x_max,Nx), np.linspace(0,y_max,Ny)
    X, Y = np.meshgrid(x_range, y_range) # get mesh grids
    B = b_func(X,Y) # interpolate fuel function onto grid

    grass_fuel, grass_pc, grass_std = grass # identify the mean b_value grass will have, and the u_pc value to assign to it
    tree_fuel, tree_pc, tree_std = trees
    house_fuel, house_pc, house_std = house

    u_pc_arr = np.zeros_like(B) + grass_pc # get default u_pc setting to grass

    # for now just do brute force for loop over all DOF
    for x in range(Nx):
        for y in range(Ny):
            dof = B[x,y] # get dof
            if (abs(dof - tree_fuel) <= (2*tree_std)): # value should lie within 2 std of mean 95% of times. 
            # in rare case when it is left as fuel => random error.
                u_pc_arr[x,y] = tree_pc
            elif (abs(dof - house_fuel) <= (2*house_std)):
                u_pc_arr[x,y] = house_pc
    
    return u_pc_arr

def v(x,y,t):
    return (np.cos(np.pi/4)+x[0]*0 , np.sin(np.pi/4)+x[0]*0)

def u0(x,y):
    return (6*np.exp(-5e-2 * ((x-10)**2 + (y-10)**2)))

# --- set model parameters ---
kappa = 1e-1
eps = 3e-1
alpha = 1e-3
q = 1
x_min, x_max, Nx = 0, 40, 128
y_min, y_max, Ny = 0, 40, 128
t_min, t_max, Nt = 0, 10, 100

model_params = [kappa, eps, alpha, q]
time_and_space_params = [x_min, x_max, y_min, y_max, t_min, t_max, Nx, Ny, Nt]

# --- control flags ---
vary_wind = [False, "constant", np.pi/4, np.pi/4]
vary_position = [True, "gaussian", 1., 3.0]
save = [True, "toy_position_map.npy", "toy_position_directions.npy", "toy_position_times.npy"]

times_to_extract = np.array([t_max])
num_trials = 100

# --- material properties ---
grass_obj = (0.25, 3.0, 0.05)  # [mean_fuel_fraction, u_pc_to_assign, fuel_std]
tree_obj  = (0.75, 4.0, 0.10)
house_obj = (0.90, 2.0, 0.10)

# --- Generate u_pc field ---
u_pc = make_upc(simple_rural, x_max, y_max, Nx, Ny, grass_obj, tree_obj, house_obj)

# --- Run trials ---
result, variable_varied, times_extracted = run_trials(
    model_params,
    time_and_space_params,
    u0,
    simple_rural,
    v,
    u_pc,
    times_to_extract,
    num_trials,
    vary_wind,
    vary_position,
    save
)

# --- Compute probability map ---
grid_dim = (64, 64)
risk_index = compute_probabilities(grid_dim, result, time_and_space_params)

# --- Plot ---
save_fig = [True, "toy_riskMap_plot_position.png"]  # FIXED variable name (was sav_fig)
plot_heatmaps_over_time(risk_index, times_extracted, save_fig, cmap="viridis")

