import scipy.optimize as opt
from wildfire import wildfire
import numpy as np
import matplotlib.pyplot as plt

class PosFunc:
    def __init__(self, a, c, x_center, y_center, dx, dy):
        self.a, self.c = a, c
        self.xc, self.yc = x_center, y_center
        self.dx, self.dy = dx, dy
    def __call__(self, x, y):
        xc = self.xc + self.dx
        yc = self.yc + self.dy
        return self.a * np.exp(-self.c * ((x-xc)**2 + (y-yc)**2))

'''
Model Params class, static
'''
class wildFireModel:
    def __init__(self, kappa, eps, alpha, q, xmin, xmax, ymin, ymax, tmin, tmax, Nx, Ny, Nt, time_method="RK4", space_method="FD"):

        self.space_method = space_method
        self.time_method = time_method 
        self.sparse=False
        self.last = True
        acc=2
        self.kappa = kappa
        self.eps = eps
        self.alpha = alpha
        self.q = q
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax
        self.tmin = tmin
        self.tmax = tmax
        self.Nx = Nx
        self.Ny = Ny
        self.Nt = Nt

fuel_properties = {"forest_beta":0.9, "forest_u":3.5, "shrub_beta":0.45, "shrub_u":3.0,
                "grass_beta":0.2, "grass_u":2.5}


class experimental_params:
    def __init__(self, fuel_properties, default_wind_func, default_u0, getAssetValueMap):
        self.fuel_properties = fuel_properties
       #  self.varying_param = varying_param
        self.default_wind = default_wind_func
        self.default_u0 = default_u0
        self.getAssetValueMap = getAssetValueMap
    
    def get_varying_functions(self, num_trials, modelParams, varying_param):
        mean = varying_param[1]
        std = varying_param[2]

        """if varying_param[0]=="wind":
            wind_dirs = (np.random.randn(num_trials) * std) + mean
            amplitude = varying_param[3]
            wind_funcs = [lambda x,y,t: (amplitude*np.cos(direction)+x*0, amplitude*np.sin(direction)+x*0) for direction in wind_dirs]
            return wind_dirs, wind_funcs"""

        if varying_param[0]=="position":
            x_center = modelParams.xmin + (modelParams.xmax-modelParams.xmin)/4
            y_center = modelParams.ymin + (modelParams.ymax-modelParams.ymin)/4
            a,c = varying_param[3], varying_param[1]
            perturbations = np.random.rand(num_trials, 2) * std
            pos_funcs = [PosFunc(a, c, x_center, y_center, dx, dy) for dx, dy in perturbations]
            #pos_funcs = [
            #lambda x, y, dx=dx, dy=dy: a * np.exp(-c * ((x - (x_center + dx))**2 + (y - (y_center + dy))**2))
            #for dx, dy in perturbations
            #]  
            return perturbations, pos_funcs

        else:
            print("No parameter specified for varying, use default functions")
            return None

    def b0(self, x,y, xmid, ymid, forest_beta, grass_beta, shrub_beta):
        x_rows, x_cols = x.shape
        y_rows, y_cols = y.shape
        B = np.where(x <= xmid, forest_beta, grass_beta).astype(float)
        shrub_mask = (x >= xmid) & (y <= ymid)   
        B[shrub_mask] = shrub_beta

        # homogenous dirichlet boundary conditions
        B[0,:] = np.zeros(x_cols)
        B[-1,:] = np.zeros(x_cols)
        B[:,0] = np.zeros(y_rows)
        B[:,-1] = np.zeros(y_rows)
        return B
            
    def get_default_domain(self, modelParams):
        # returns the default domain with 3 materials, forest on left half and grass/shurbs on right half
        # for fuel we want to return a function that can interpolate on X,Y

        forest_beta = self.fuel_properties["forest_beta"]
        grass_beta = self.fuel_properties["grass_beta"]
        shrub_beta = self.fuel_properties["shrub_beta"]
        xmid = (modelParams.xmin + modelParams.xmax) // 2
        ymid = (modelParams.ymin + modelParams.ymax) // 2

        
        x_range = np.linspace(modelParams.xmin, modelParams.xmax, modelParams.Nx)
        y_range = np.linspace(modelParams.ymin, modelParams.ymax, modelParams.Ny)
        X, Y = np.meshgrid(x_range, y_range)
        B= self.b0(X,Y, xmid, ymid, forest_beta, grass_beta, shrub_beta)
        
        u_pc = np.zeros_like(B)
        u_pc[B==forest_beta] = self.fuel_properties["forest_u"]
        u_pc[B==grass_beta] = self.fuel_properties["grass_u"]
        u_pc[B==shrub_beta] = self.fuel_properties["shrub_u"]

        asset_value_map, fuel, U_pc = self.getAssetValueMap(B, u_pc) # get asset value map.

        return fuel, U_pc, asset_value_map

# Probabilistic Risk Map Class and helper functions

class probabilisticMap:

    def __init__(self, modelParams, expParams, gridDim, b0, u_pc):
        self.modelParams = modelParams
        self.expParams = expParams
        self.gridDim = gridDim
        self.u_pc = u_pc
        self.default_b0 = b0

        self.physical_parameters = {    
        'kap': modelParams.kappa, # diffusion coefficient
        'eps': modelParams.eps, # inverse of activation energy
        'upc': self.u_pc, # u phase change
        'q': modelParams.q, # reaction heat
        'alp': modelParams.alpha, # natural convection     # Domain
        'x_lim': (modelParams.xmin, modelParams.xmax), # x-axis domain 
        'y_lim': (modelParams.ymin, modelParams.ymax), # y-axis domain
        't_lim': (modelParams.tmin, modelParams.tmax) # time domain
        }
        self.riskIndex = None  

    def run_sim(self, u, V, b0): # take wind and intial fire as inputs
        params = self.modelParams
        wildfireModelObject = wildfire.Fire(**self.physical_parameters)      
        t, X, Y, U, B = wildfireModelObject.solvePDE(params.Nx, params.Ny, params.Nt, u, b0, V, 
                            params.space_method, params.time_method, last=params.last, sparse=params.sparse)
        return t, X, Y, U, B
    
    def extract_burnt_dofs(self, B, tol):
        ### MODIFIED FUNCTION TO ONLY EXTRACT FOR THE LAST TIME-STEP.
       #  t_per_step = self.modelParams.tmax / self.modelParams.Nt
      # time_steps_to_extract = np.round((times_to_extract / t_per_step)) # round the time inputs to exact integers to use as indexes

        burnt_areas = (B[:, :] <= tol)
        
        return burnt_areas    #   , (time_steps_to_extract)*(self.modelParams.tmax/self.modelParams.Nt)
    
    def run_varying_trials(self, varyingParam, num_trials, tol, save):
        Nx, Ny = self.modelParams.Nx, self.modelParams.Ny
        result = np.zeros((num_trials, Nx, Ny))
        fire_state =  np.zeros((num_trials, Nx, Ny))
        fuel_state = np.zeros((num_trials, Nx, Ny))

        varying_variable = self.expParams.get_varying_functions(num_trials, self.modelParams, varyingParam)
        if varying_variable != None :
            perturbations, functions = varying_variable
            for (idx, func)in enumerate(functions):
                if varyingParam[0]=="wind":
                    t, X, Y, U, B = self.run_sim(self.expParams.default_u0, func, self.default_b0)
                elif varyingParam[0]=="position":
                    t, X, Y, U, B = self.run_sim(func, self.expParams.default_wind, self.default_b0)
                    
                burnt_area = self.extract_burnt_dofs(B, tol)
                result[idx , : , :] = burnt_area
                fire_state[idx, :, :] = U[:, :] ### EXTRACT THE LAST FIRE AND FUEL STATE FOR USE IN NEXT SIMULATION
                fuel_state[idx, :, :] = B[:, :]

            if save[0]:
                np.save(save[1], result)
                np.save(save[2], perturbations)
                np.save(save[3], times_extracted)
            self.variable_varied = perturbations
            return result, perturbations, fire_state, fuel_state
    
    def run_trials_from_fields(self, tol, save, u0_fields, b0_fields):
        
    #   assert (np.shape(u0_fields) == np.shape(u0_fields))
        num_trials, Nx, Ny = np.shape(u0_fields)
        result = np.zeros((num_trials, Nx, Ny))
        fire_state =  np.zeros((num_trials, Nx, Ny))
        fuel_state = np.zeros((num_trials, Nx, Ny))

        for trial in range(num_trials):
            u = u0_fields[trial,:,:]
            b = b0_fields[trial,:,:]
            t, X, Y, U, B = self.run_sim(u, self.expParams.default_wind, b)
            burnt_area = self.extract_burnt_dofs(B, tol)
            result[trial , : , :] = burnt_area
            fire_state[trial, :, :] = U[:, :] ### EXTRACT THE LAST FIRE AND FUEL STATE FOR USE IN NEXT SIMULATION
            fuel_state[trial, :, :] = B[:, :]
        
        return result, fire_state, fuel_state

        
    def compute_probabilites(self, result):
        num_trials, Nx, Ny = np.shape(result)
        # do probabilistic mapping per dofs
        # sum booleans across axis 1, so that output is [Nx , Ny]
        sum_per_dof = np.sum(result.astype(float), axis=0) # get how many times each dof burns
        # make grid
        factor_x , factor_y = int(self.modelParams.Nx/self.gridDim[0]), int(self.modelParams.Ny/self.gridDim[1])
        risk_index = sum_per_dof.reshape(self.gridDim[0], factor_x, self.gridDim[1], factor_y).sum(axis=(1,3)) # reshape and sum
        risk_index = risk_index / (num_trials * factor_x * factor_y)

        self.risk_index = risk_index
        return risk_index

    """ deprecated """
    def plot_init_domain(self, cmap='viridis'):
        x_range = np.linspace(self.modelParams.xmin, self.modelParams.xmax, self.modelParams.Nx)
        y_range = np.linspace(self.modelParams.ymin, self.modelParams.ymax, self.modelParams.Ny)
        X, Y = np.meshgrid(x_range, y_range)
        B= self.b0(X,Y)

        fig,ax = plt.subplots(2,1)
        im = ax[0].imshow(B, cmap=cmap, vmin=0, vmax=1, origin='lower')
        cbar1 = fig.colorbar(im, shrink=0.9, pad=0.02)
        cbar1.set_label("Fuel Fraction")
        ax[0].axis('on')
        
        im2 = ax[1].imshow(self.u_pc, cmap=cmap, vmin=0, vmax=4, origin='lower' )
        cbar2 = fig.colorbar(im2, shrink=0.9, pad=0.02)
        cbar2.set_label("u_pc")
        ax[1].axis('on')
        
        plt.show()
        return fig
        
    """ deprecated """
    def plot_heatmaps_over_time(self, cmap='viridis', show_grid=True):

        data = self.risk_index
        # assert data.ndim == 3, "data must be 3D (time, Nx, Ny)"
        n_times =  1
        vmin, vmax = np.nanmin(data[1:-1, 1:-1]), np.nanmax(data[1:-1, 1:-1])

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
            ax.axis('on')

        # Hide any unused subplots
        for ax in axes.flat[n_times:]:
            ax.set_visible(False)
        # Add a single colorbar
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.9, pad=0.02)
        cbar.set_label("Risk Index")
        # plt.tight_layout()
        plt.show()
        return fig