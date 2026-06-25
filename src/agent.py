import scipy.optimize as opt
from wildfire import wildfire
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import zoom

from src.baseClasses import wildFireModel, experimental_params, probabilisticMap
from src.utils import *
from src.optimizer import Optimizer

class Agent:
    def __init__(self, kappa, eps, alpha, q, x_min, x_max, Nx, y_min, y_max, Ny, dt, time_step, num_trials, tol, gridDim, fuel_properties, default_wind, default_u0, get_asset_value_map):
        self.current_time = 0
        self.dt = dt
        Nt = int(np.rint((time_step - self.current_time)/self.dt))
        self.time_step = time_step

        self.default_modelParams = wildFireModel(kappa, eps, alpha, q, x_min, x_max, y_min, y_max, 0, self.time_step, Nx, Ny, Nt)
        self.expParams = experimental_params(fuel_properties, default_wind, default_u0, get_asset_value_map)
        
        self.gridDim = gridDim
        self.num_trials = num_trials
        self.tol = tol
        self.assetMap = None    
    
    def optimize_standard(self, probMap, numPoints, shift, drop_vol,fire_fields, u_pc, b0_fields, save, time, delta_time=None, plot_optimizer_results=False):
        self.optimizer = Optimizer(probMap, fire_fields)
        asset_map = self.assetMap
        phi = self.optimizer.optimized_calculate_phi(asset_map, time)
        (idx_x, idx_y), theta_shift= self.optimizer.get_initial_guess(numPoints, shift, time) # get optimal spray-indices and initial guess for angle
        new_u_pc, new_fire_field = spray_in_rectangle(np.copy(u_pc), np.copy(fire_fields), idx_x, idx_y, numPoints, shift, theta_shift, drop_vol) # define new u_pc map.
        return new_u_pc, phi, new_fire_field 
        
    
    def optimize(self, probMap, numPoints, shift, drop_vol, fire_fields, u_pc, b0_fields, save, get_asset_value_map, time, delta_time, plot_optimizer_results=False):

        self.optimizer = Optimizer(probMap, fire_fields)
        asset_map = get_asset_value_map(self.optimizer.probMap.risk_index)
        phi = self.optimizer.optimized_calculate_phi(asset_map, time)
        (idx_x, idx_y), theta_shift= self.optimizer.get_initial_guess(numPoints, shift) # get optimal spray-indices and initial guess for angle
        print(f"Theta shift is : {np.rad2deg(theta_shift)}")

        # compute num-trials to simulate forward (between 0 and 3 only)
        num_trials = np.clip(np.shape(fire_fields)[0], a_min=1, a_max=3)
        fire_fields_shortened, b0_fields_shortened = fire_fields[:num_trials, :, :], b0_fields[:num_trials, :, :]
        const_area = numPoints * shift  
        global_min, global_max = 8,12

        def f(length): ### objective function
            shift = np.floor(const_area / length)
            new_u_pc, updated_fire_field = spray_in_rectangle( np.copy(u_pc), np.copy(fire_fields_shortened), idx_x, idx_y, length, shift, theta_shift, drop_vol) # define new u_pc map.
            try:
                post_risk_idx, new_fire_fields, new_fuel_fields, new_probMap = self.step(updated_fire_field, new_u_pc, b0_fields_shortened, save, time, (time+delta_time) ) # run trials with the new u_pc map
            except Exception as e:
                return np.inf

            post_spray_burn_area = np.sum(post_risk_idx, axis=(0,1))   # compute burned area, from sum of avg fuel_fields 
            return post_spray_burn_area 

        # log optimizer values, do direct optimization from these values (don't use scipy)
        eval_length, eval_metric = [], []
        for length in np.linspace(global_min, global_max, 4):
            val = f(length)
            eval_length.append(length)
            eval_metric.append(val)

        sorted_indices = np.argsort(eval_metric)
        optimal_length = eval_length[sorted_indices[0]]

        optimal_shift = np.floor(const_area / optimal_length)
        print(f"Optimal length is {optimal_length}, with shift value {optimal_shift}")

        proposed_u_pc, new_fire_field = spray_in_rectangle(np.copy(u_pc), np.copy(fire_fields), idx_x, idx_y, optimal_length, optimal_shift, theta_shift, drop_vol)
        if ( not plot_optimizer_results):
            return proposed_u_pc, phi, new_fire_field
        else:
            return proposed_u_pc, phi, new_fire_field, (eval_length, eval_metric)

    
    def first_step(self, varying_param, save):
        if False: # self.current_time != 0:
            print("Reinitialize the agent.")
        else:
            default_params = self.default_modelParams
            default_b0, default_Upc, asset_valueMap = self.expParams.get_default_domain(self.default_modelParams)
            probMap = probabilisticMap(self.default_modelParams, self.expParams, self.gridDim, default_b0, default_Upc)
            result, var_varied, fire_fields, old_fuel_fields = probMap.run_varying_trials(varying_param, self.num_trials, self.tol, save)
            risk_idx = probMap.compute_probabilites(result)
            self.current_time += self.time_step
            self.assetMap = asset_valueMap

            return risk_idx, fire_fields, old_fuel_fields, default_Upc, probMap
    
    def step(self, fire_fields, u_pc, b0_fields, save, init_time, end_time):

        # self.current_time = init_time
        Nt = int(np.rint((end_time - init_time)/self.dt))
        kappa, eps, alpha  = self.default_modelParams.kappa, self.default_modelParams.eps, self.default_modelParams.alpha, 
        q, x_min, x_max, = self.default_modelParams.q, self.default_modelParams.xmin, self.default_modelParams.xmax
        y_min, y_max, Nx, Ny =  self.default_modelParams.ymin, self.default_modelParams.ymax, self.default_modelParams.Nx, self.default_modelParams.Ny
        
        modelParams_new = wildFireModel(kappa, eps, alpha, q, x_min, x_max, y_min, y_max, init_time, end_time, Nx, Ny, Nt)
        default_b0 = np.mean(b0_fields, axis=0)
        ### NOTE : TO USE NEW WIND IN FUTURE STEPS, SIMPLY USE A NEW EXPPARAMS OBJECT. 
        probMap = probabilisticMap(modelParams_new, self.expParams, self.gridDim, default_b0, u_pc)
        result, fire_fields, fuel_fields = probMap.run_trials_from_fields(self.tol, save, fire_fields, b0_fields)
        risk_idx = probMap.compute_probabilites(result)
       #  print(f"Simulated time: {init_time} : {end_time}")
        # self.current_time = end_time

        return risk_idx, fire_fields, fuel_fields, probMap
        
    """
    deprecated.
    """
    def plot(self, risk_idx, fire_fields, fuel_fields, u_pc, get_asset_value_map, old_fire_fields=None):

        asset_map = self.assetMap # larger map.

        fig, ax = plt.subplots(2,2, tight_layout=True)
        im1 = ax[0,0].imshow(risk_idx, cmap='viridis', origin='lower')
        cbar1 = fig.colorbar(im1)
        ax[0,0].imshow(asset_map, cmap='gray', origin='lower', alpha=0.3)

        ax[0,0].set_title(f"Risk Map at time {self.current_time}")

        im2 = ax[0,1].imshow(fire_fields[0,:,:], origin='lower', cmap='viridis')
        cbar2 = fig.colorbar(im2)
        ax[0,1].set_title(f"Temperature Field")

        # combine asset and fuel field on 1 plot
        fuel = fuel_fields[0,:,:]
        ### USE SCIPY INTERPOLATION TO GET FROM COARSE ASSET-MAP TO SMOOTHER / LARGER MAP FOR NOW
        asset_map_largerDomain = zoom(asset_map, zoom=2, order=1)
        combined_map = np.where(asset_map_largerDomain==0, fuel, 2)

        im3 = ax[1,0].imshow(combined_map, origin='lower', cmap='viridis')
        cbar3 = fig.colorbar(im3)
        ax[1,0].set_title(f"Burnt Fuel and Asset position")

        if old_fire_fields is not None:
            im4 = ax[1,1].imshow(old_fire_fields[-1,:,:], origin='lower', cmap='viridis')
            cbar4 = fig.colorbar(im4)
            ax[1,1].imshow(u_pc, cmap='gray', origin='lower', alpha=0.3)
            ax[1,1].set_title(f"Temp Field Before Sim, with Spray Overlay ")
        else:
            im4 = ax[1,1].imshow(u_pc, origin='lower', cmap='viridis')
            cbar4 = fig.colorbar(im4)
            ax[1,1].set_title("Ignition Field")
        return fig 