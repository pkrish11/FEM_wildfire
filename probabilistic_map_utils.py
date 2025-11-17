'''
all functions used for running experiments, to generate probabilistic maps.
'''

from wildfire import wildfire
import numpy as np
import matplotlib.pyplot as plt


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

    # choice of counting risk index -> divide the sum in each grid block by (num_trials * number of dofs per grid block)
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

# define a class with several parameters, which can be passed into run_sim or run_trials 
# finish up later.
"""
class sim_parameters:
    def __init__(physical_params):
        self.kappa, self.eps, self.alp, self.q = model_params
        self.x_min, self.x_max, self.y_min, self.y_max, self.t_min, self.t_max, self.Nx, self.Ny, self.Nt = time_and_space_params
        # Numerical #
        # Default params
        self.space_method = 'FD'
        self.acc = 2
        self.sparse = False
        # Time
        self.time_method = 'RK4'
        self.last = False

        self.physical_parameters =  {    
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
"""
