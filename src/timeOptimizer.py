import numpy as np
import scipy.optimize as opt
from wildfire import wildfire
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import zoom, gaussian_filter
import time as time
import skopt as skopt

from src.baseClasses import wildFireModel, experimental_params, probabilisticMap
from src.utils import *
from src.gridSearch import *
from src.optimizer import Optimizer
from src.agent import Agent
from src.objectiveFunc import f_pickable
import multiprocessing as mp


class TimeOptimizer:
    def __init__(self, agent, end_time, assetMapFunc, min_time, maxSprays):
        self.agent = agent
        self.end_time = end_time
        self.assetMapFunc = assetMapFunc
        self.min_time = min_time
        self.u_pcs = []
        self.fire_fields = []
        self.fuel_fields = []
        self.risk_maps = []
        self.times = []
        self.current_time = 0
        self.maxSprays = maxSprays
        self.numSprays = 0
        self.init_probMap = None
        self.phi_fields = []
    
    def reset_object(self):
        self.u_pcs = []
        self.fire_fields = []
        self.fuel_fields = []
        self.risk_maps = []
        self.times = []
        self.numSprays = 0
        self.current_time = 0
        self.init_probMap = None
        self.phi_fields = []


    def getBurnMetrics(self):
        """ define function to get mean and standard deivation in burnt area and asset from last set of stored fuel-fields. """
        fuel_fields = self.fuel_fields[-1]
        Nx, Ny = fuel_fields.shape[1], fuel_fields.shape[2]
        boolean_fields = (fuel_fields <= 1e-3) # assign True wherever burnt, and False elsewhere.
        sums_burnt_area = np.sum(fuel_fields, axis=(1,2)) / (Nx*Ny)
        mean_burn_area = np.mean(sums_burnt_area)
        std_burn_area= np.std(sums_burnt_area)
        worst_burn_area = np.min(sums_burnt_area)

        asset_map = self.agent.assetMap
        asset_mask = (asset_map != 0)
        asset_burnt = boolean_fields & asset_mask # (num_fields, Nx, Ny) sized array, 1 wherever asset and burnt, 0 otherwise.
        asset_sums = np.sum(asset_burnt, axis=(1,2)) / np.sum(asset_mask) # (num_fields, ) sized array
        mean_burn_asset = np.mean(asset_sums)
        std_burn_area = np.std(asset_sums)
        worst_burn_asset = np.min(asset_sums)

        return sums_burnt_area, asset_sums

        """burnt_asset = []
        burnt_areas = []
        for (i, riskmap) in enumerate(self.risk_maps):
            area = np.sum(riskmap, axis=(0,1)) / (riskmap.shape[0] * riskmap.shape[1])
            burnt_areas.append(area)

            asset_map = self.agent.assetMap # larger asset map, reshape to risk map dims
            asset_map_smaller = reshape_map(asset_map, riskmap)

            asset_mask = asset_map_smaller  != 0
            asset_sum = np.sum(riskmap[asset_mask]) / np.sum(asset_mask)
            burnt_asset.append(asset_sum)
        
        return burnt_areas, burnt_asset"""

    def plot_simulation(self):

        plotting = self.risk_maps
        vmax = np.max(np.array(self.risk_maps), axis=(0,1,2))
        asset_map = reshape_map(self.agent.assetMap, self.risk_maps[0])
        
        fig, ax = plt.subplots(len(plotting), 2, figsize=(7,15))

        for i in range(len(plotting)):
            riskMap = plotting[i]
            im = ax[i,0].imshow(riskMap, origin='lower', vmin=0, vmax=vmax, cmap='viridis')
            ax[i,0].set_title(f"Risk Map at time {self.times[i]}")
            ax[i,0].imshow(asset_map, cmap='gray', alpha=0.3, origin='lower')
            
            zoomed_asset = self.agent.assetMap
            u_pc = self.u_pcs[i] 
            fire_mean =np.mean(self.fire_fields[i], axis=0)
            fire_max = np.max(self.fire_fields, axis=(0,1,2))
            u_pc_mask = (u_pc> 4.)
            if (i==0):
                ax[i,1].imshow(u_pc_mask, origin='lower') 
                ax[i,1].set_title("Initial u_pc field")
            else:
                im2 = ax[i,1].imshow(fire_mean, origin='lower', vmin=0, vmax=8)
                ax[i,1].imshow(u_pc_mask, cmap='gray', alpha=0.6, origin='lower') # overlay spray position.
                ax[i,1].imshow(zoomed_asset,cmap='gray', alpha=0.2, origin='lower' ) # overlay assets
                ax[i,1].set_title("Temperature Field and Spray Location")

        cbar = fig.colorbar(im, label="Burn Probability")
        cbar2 = fig.colorbar(im2, label="Temperature")
        fig.tight_layout()
        return fig

    
    def update_lists(self, time=None, u_pc=None, fire_fields=None, fuel_fields=None, riskmap=None, phi=None):

        if time is not None:
            self.times.append(time)
        if u_pc is not None:
            self.u_pcs.append(u_pc.copy())
        if fire_fields is not None: 
            self.fire_fields.append(fire_fields.copy())
        if fuel_fields is not None:
            self.fuel_fields.append(fuel_fields.copy())
        if riskmap is not None:
            self.risk_maps.append(riskmap.copy())
        if phi is not None:
            self.phi_fields.append(phi.copy())
    
    def first_step_no_spray(self, varying_param, numPoints, shift, drop_volume, save):
        risk, fire_fields, fuel_fields, u_pc, probMap = self.agent.first_step(varying_param, save) # make step upto min_time
        self.current_time = self.min_time 
        self.update_lists(self.current_time, u_pc, fire_fields, fuel_fields, risk)
        self.init_probMap = probMap
        print(f"Simulated First step upto {self.current_time}")
    
    def global_bayesian_opt(self, numPoints, shift, drop_volume, save, asset_weight, total_time):
        if self.current_time != self.min_time:
            print("Not at min time step.")
            return None
        #crns = get_crns(num_fields_total=self.fuel_fields[-1].shape[0] , num_fields_wanted=5)
        #print(f"Random Indices being Used : {crns}")

        # Otimizing Expected(burn area) over all trials
        Nx, Ny = self.fuel_fields[-1].shape[1] , self.fuel_fields[-1].shape[2]
        fuel_field =  self.fuel_fields[-1][:, :, :]  # np.mean(self.fuel_fields[-1], axis=0).reshape(1, Nx, Ny) 
        fire_field =  self.fire_fields[-1][:, :, :] # np.mean(self.fire_fields[-1], axis=0).reshape(1, Nx, Ny) 
        u_pc = self.u_pcs[-1]
        log_x = []
        log_f = []
        asset_map = reshape_map(self.agent.assetMap, self.risk_maps[-1])
        current_time = self.current_time
         # define objective function
        def f(x):
            spray2 = np.clip(self.current_time + self.min_time + x[0], a_min=0, a_max=self.end_time-2*self.min_time)
            spray3 = np.clip(spray2 + self.min_time + x[1], a_min=spray2+ self.min_time, a_max=self.end_time-self.min_time)
            spray4 = np.clip(spray3 + self.min_time + x[2], a_min=spray3 + self.min_time, a_max=self.end_time+1)
            
            # simulate upto spray 2 and make spray
            risk2, fire2_, fuel2, prob2 = self.agent.step(fire_field, u_pc, fuel_field, save, init_time=self.current_time, end_time=spray2)
            u_pc2, phi2, fire2 = self.agent.optimize_standard(prob2, numPoints, shift, drop_volume, fire2_, u_pc, fuel2, save, time=spray2) 

            # simulate upto spray 3 and make spray
            risk3, fire3_, fuel3, prob3 = self.agent.step(fire2, u_pc2, fuel2, save, init_time=spray2, end_time=spray3)
            u_pc3, phi3, fire3 = self.agent.optimize_standard(prob3, numPoints, shift, drop_volume, fire3_, u_pc2, fuel3, save, time=spray3)

            # simulate upto spray 4 and make spray
            risk4, fire4_, fuel4, prob4 = self.agent.step(fire3, u_pc3, fuel3, save, init_time=spray3, end_time=spray4)
            u_pc4, phi4, fire4 = self.agent.optimize_standard(prob4, numPoints, shift, drop_volume, fire4_, u_pc3, fuel4, save, time=spray4)

            # simulate until end time
            risk5, fire5, fuel5, prob5 = self.agent.step(fire4, u_pc4, fuel4, save, init_time=spray4, end_time=total_time)
            smooth_risk = gaussian_filter(risk5, sigma=1)
            weighted_burnt_area = np.sum(smooth_risk * np.exp(asset_weight*asset_map), axis=(0,1))
            # cVar = get_cvar_value(0.8, self.agent.assetMap, fuel5, asset_weight)
            # metric = weighted_burnt_area 

           #  log_x.append(x)
            # log_f.append(weighted_burnt_area)
            return weighted_burnt_area 

        bounds = [(0,20), (0, 20), (0,20)]    
        x0 = [[0,0,0], [0,10,0], [10,0,0], [0,0,10], [0,5,0]] # initial guesses for good points
        bounds =[(0,self.end_time-self.min_time), (0,self.end_time-self.min_time), (0,self.end_time-self.min_time)]
        result = skopt.gp_minimize(f, bounds, n_calls=30, verbose=False, x0=x0)
        
        #print(f"Optimal schedule suggested by Bayesian Optimization is {result.x}")
        #print("Starting Search over all trials with top 5 candidates")
        #idx = np.argsort(result.func_vals)[:5]
        #x_iters = np.array(result.x_iters, dtype=object)
        #top_5_x = x_iters[idx]
        #fuel_field =  self.fuel_fields[-1][:, :, :]  # get full fields
        #fire_field =  self.fire_fields[-1][:, :, :]
        #func_vals = []
        #for x in top_5_x:
        #    func_vals.append(f(x))

       # min_x = top_5_x[np.argsort(func_vals)[0]]

        return result, (log_x, log_f)   # , (top_5_x, func_vals, min_x)
        

    def global_optimize(self, numPoints, shift, drop_volume, save, asset_weight, total_time):
        """
        function to optimize globally for the location of all 4 spray points, first_step_no_spray must be called first.
        total_time is the time at which burnt area must be minimized, must be larger than self.end_time (which is last feasible spray time)
        """
        if self.current_time != self.min_time:
            print("Not at min time step.")
            return None

        #crns = get_crns(num_fields_total=self.fuel_fields[-1].shape[0] , num_fields_wanted=3)
        #print(f"Random Indices being Used : {crns}")

        # optimizing Expected(burn area) over all trials.
        Nx, Ny = self.fuel_fields[-1].shape[1] , self.fuel_fields[-1].shape[2]
        fuel_field =  self.fuel_fields[-1][:, :, :]  # np.mean(self.fuel_fields[-1], axis=0).reshape(1, Nx, Ny) 
        fire_field =  self.fire_fields[-1][:, :, :] # np.mean(self.fire_fields[-1], axis=0).reshape(1, Nx, Ny) 
        u_pc = self.u_pcs[-1]
        log_x = []
        log_f = []
        asset_map = reshape_map(self.agent.assetMap, self.risk_maps[-1])

        objective_function = f_pickable
        agent = self.agent
        
        # define objective function
        def f(x):
            spray2, spray3, spray4 = x[0], x[1], x[2]
            
            # simulate upto spray 2 and make spray
            risk2, fire2_, fuel2, prob2 = self.agent.step(fire_field, u_pc, fuel_field, save, init_time=self.current_time, end_time=spray2)
            u_pc2, phi2, fire2 = self.agent.optimize_standard(prob2, numPoints, shift, drop_volume, fire2_, u_pc, fuel2, save, time=spray2) 

            # simulate upto spray 3 and make spray
            risk3, fire3_, fuel3, prob3 = self.agent.step(fire2, u_pc2, fuel2, save, init_time=spray2, end_time=spray3)
            u_pc3, phi3, fire3 = self.agent.optimize_standard(prob3, numPoints, shift, drop_volume, fire3_, u_pc2, fuel3, save, time=spray3)

            # simulate upto spray 4 and make spray
            risk4, fire4_, fuel4, prob4 = self.agent.step(fire3, u_pc3, fuel3, save, init_time=spray3, end_time=spray4)
            u_pc4, phi4, fire4 = self.agent.optimize_standard(prob4, numPoints, shift, drop_volume, fire4_, u_pc3, fuel4, save, time=spray4)

            # simulate until end time
            risk5, fire5, fuel5, prob5 = self.agent.step(fire4, u_pc4, fuel4, save, init_time=spray4, end_time=total_time)
            smooth_risk = gaussian_filter(risk5, sigma=1)
            weighted_burnt_area = np.sum(smooth_risk * np.exp(asset_weight*asset_map), axis=(0,1))

            # cVar = get_cvar_value(0.8, asset_map, fuel5, asset_weight)
            log_x.append(x)
            log_f.append(weighted_burnt_area)
            # t2 = time.time()
            # print(f"Time taken in s : {t2-t1}")

            return weighted_burnt_area # cVar

         # define bounds for all 4 time_steps
        lb, ub, A = get_constraint_matrix(self.current_time, self.min_time, self.end_time, dim=3)
        constraint = opt.LinearConstraint(A, lb=lb, ub=ub)
        x0 = np.array([2*self.min_time, 4*self.min_time, 5*self.min_time])
        
        bounds = [(20,self.end_time-(2*self.min_time)), (30,self.end_time-self.min_time), (40,self.end_time)]
        integrality = [1,1,1]
        result = opt.differential_evolution(f, bounds=bounds, constraints=constraint, integrality=integrality, polish=False, maxiter=15,
                                            disp=True, updating="immediate", popsize=4, x0=x0, tol=5e-4, atol=100)
    #    vals, func_vals, minimum = grid_search(f, self.current_time, self.min_time, self.end_time)

    #    result = opt.differential_evolution(objective_function, bounds=bounds, constraints=constraint, integrality=integrality, polish=False, maxiter=8,
    #                                        disp=True, args=(agent, self.current_time, total_time, self.init_probMap, numPoints, shift, drop_volume, fire_field, u_pc, fuel_field, save, asset_map, asset_weight), 
    #                                        workers=1, updating="immediate", popsize=5)

        return result, (log_x, log_f) 
    #    return (vals, func_vals, minimum ), (log_x, log_f)

    #### Try switching to 3D Optimization with keeping first spray fixed.
        
    
    def first_step_and_spray(self, varying_param, numPoints, shift, drop_volume, save):

        if self.numSprays >= self.maxSprays: 
            self.reset_object()
            print("Optimizer Reset")

        risk, fire_fields, fuel_fields, u_pc, probMap = self.agent.first_step(varying_param, save)
        u_pc_new, phi1, new_fire_fields = self.agent.optimize_standard(probMap, numPoints, shift, drop_volume, fire_fields, u_pc, fuel_fields, save, time=self.min_time)
        
        self.update_lists(u_pc = u_pc)
        self.current_time = self.min_time # set current time to the timepoint until which we have simulated.
        self.update_lists(self.current_time, u_pc_new, new_fire_fields, fuel_fields, risk, phi1)
        self.numSprays += 1 
       #  print(f"First spray made at {self.current_time}")
    
    def step_noOptimize(self, time, save):
        
        fuel_fields = self.fuel_fields[-1]
        fire_fields = self.fire_fields[-1]
        u_pc = self.u_pcs[-1]
        
       #  print(f"Simulated from {self.current_time} to {time}")

        riskmap, fire1, new_fuel, prob1 = self.agent.step(fire_fields, u_pc, fuel_fields, save, init_time=self.current_time, end_time=time)
        self.update_lists(time, u_pc, fire1, new_fuel, riskmap)
        self.current_time = time
       
        return riskmap


    def step_and_optimize(self, spray_time, numPoints, shift, drop_volume, save):
        """ 
        forward simulate until spray_time, optimize and make the spray, and update fuel fields lists.
        """
        fuel_fields = self.fuel_fields[-1]
        fire_fields = self.fire_fields[-1]
        u_pc = self.u_pcs[-1]
        spray_time = np.rint(spray_time)

        riskmap, fire1, new_fuel, prob1 = self.agent.step(fire_fields, u_pc, fuel_fields, save, init_time=self.current_time, end_time=spray_time)    
        u_pc_new, phi, new_fire = self.agent.optimize_standard(prob1, numPoints, shift, drop_volume, fire1, u_pc, new_fuel, save, time=spray_time)
        self.update_lists(spray_time, u_pc_new, new_fire, new_fuel, riskmap, phi)
        self.current_time = spray_time
        self.numSprays += 1 

        # print(f"Simulated until {spray_time} and made {self.numSprays}-th spray")
    


    def optimize(self, numPoints, shift, drop_volume, save, asset_weight):
        """
        function to return the optimal time at which spray should be made, to minimize the asset-weighted burnt area until 
        next spray. Imposes constraints of min_time between spray, and leaving enough time at end to allow total numSprays to be completed atleast.
        """

        if (self.numSprays == 0):
            min_bound = self.current_time + 0.5
        else:
            min_bound = self.current_time + self.min_time
        
        max_bound = self.end_time - (self.maxSprays - self.numSprays - 1)*self.min_time
        if (max_bound - min_bound <= 1):
            print(f"Optimal spray should be at np.rint{max_bound}")
            return np.rint(max_bound), (None,None)
        
        print(f"Optimizing between {min_bound} and {max_bound}")

        Nx, Ny = self.fuel_fields[-1].shape[1] , self.fuel_fields[-1].shape[2]
        fuel_field = np.mean(self.fuel_fields[-1], axis=0).reshape(1, Nx, Ny)
        fire_field = np.mean(self.fire_fields[-1], axis=0).reshape(1, Nx, Ny)
        u_pc = self.u_pcs[-1]

        log_x = []
        log_f = []

        # distance to nearest asset_cell
        risk = self.risk_maps[-1] # get an example risk_map
        asset_map = reshape_map(self.agent.assetMap, risk)
        asset_mask_x,  asset_mask_y = np.where(asset_map != 0)
        asset_mask = np.stack([asset_mask_x, asset_mask_y], axis=0) # (2, n_assets) array holding all asset positions

        #d_asset = np.zeros_like(risk)
        #print(d_asset.shape)
        #for i in range(d_asset.shape[0]):
        #    for j in range(d_asset.shape[1]):
        #        distances = asset_mask - np.array([i,j]).reshape(2,1) # (2, n_assets) array holding all positions
        #        dist_squared = distances[0,:] ** 2 + distances[1,:] ** 2 # (1, n_assets) array
        #        d_asset[i,j] = np.sqrt(np.min(dist_squared))
        

        #### Try penalizing max temperature also.
        def burnt_area(time_to_spray):
            risk1, fire1, fuel1, prob1 = self.agent.step(fire_field, u_pc, fuel_field, save, init_time=self.current_time, end_time=time_to_spray)
            # optimize at time_to_spray
            u_pc_suggested, phi, fire1_new = self.agent.optimize_standard(prob1, numPoints, shift, drop_volume, fire1, u_pc, fuel1, save, time=time_to_spray)
            # forward simulate until max_bound, when next spray must occur. 
            risk2, fire2, fuel2, prob2 = self.agent.step(fire1_new, u_pc_suggested, fuel1, save, init_time=time_to_spray, end_time=max_bound)
            # compute burnt area from risk2, weighting it more if asset gets more.

            weighted_burnt_area = np.sum(risk2 * np.exp(asset_weight*asset_map), axis=(0,1))

            # penalize late sprats
            # time_term = 100*(time_to_spray - min_bound)

            # penalize la
            #risk_mask = (risk2 >= 0.99)
            #distance_to_asset = d_asset[risk_mask]
            #avg_dist_to_asset = np.min(distance_to_asset, axis=(0)) 
            #dist_metric = 1000 *( 1/(avg_dist_to_asset + 1e-3) )

            metric = weighted_burnt_area # + time_term
           #  print(f"Burnt Area : {weighted_burnt_area} and time metric { time_term }")
            log_x.append(time_to_spray)
            log_f.append(metric)
            print((f"Time to spray: {time_to_spray}, Burnt area: {weighted_burnt_area}"))
            return metric


        def informed_metric(time_to_spray):
            risk1, fire1, fuel1, prob1 = self.agent.step(fire_field, u_pc, fuel_field, save, init_time=self.current_time, end_time=time_to_spray)
            # optimize at time_to_spray
            u_pc_suggested, phi, fire1_new = self.agent.optimize_standard(prob1, numPoints, shift, drop_volume, fire1, u_pc, fuel1, save, time=time_to_spray)
            
            spray2, spray3, spray4 = time_to_spray + self.min_time, time_to_spray + 3*self.min_time, time_to_spray + 4*self.min_time

            risk2, fire2, fuel2, prob2 = self.agent.step(fire1_new, u_pc_suggested, fuel1, save, init_time=time_to_spray, end_time=spray2)
            u_pc2, phi2, fire2_new = self.agent.optimize_standard(prob2, numPoints, shift, drop_volume, fire2, u_pc_suggested, fuel2, save, time=spray2)
            risk3, fire3, fuel3, prob3 = self.agent.step(fire2_new, u_pc2, fuel2, save, init_time=spray2, end_time=spray3)
            u_pc3, phi3, fire3_new = self.agent.optimize_standard(prob3, numPoints, shift, drop_volume, fire3, u_pc2, fuel3, save, time=spray3)
            risk4, fire4, fuel4, prob4 = self.agent.step(fire3_new, u_pc3, fuel3, save, init_time=spray3, end_time=spray4)
            u_pc4, phi4, fire4_new = self.agent.optimize_standard(prob4, numPoints, shift, drop_volume, fire4, u_pc3, fuel4, save, time=spray4)

            risk5, fire5, fuel5, prob5 = self.agent.step(fire4_new, u_pc4, fuel4, save, init_time=spray4, end_time=self.end_time)


            weighted_burnt_area = np.sum(risk2 * np.exp(asset_weight*asset_map), axis=(0,1))

            metric = weighted_burnt_area 
            log_x.append(time_to_spray)
            log_f.append(metric)

            return metric
        
        '''for x in np.linspace(min_bound+1, max_bound-1, 25):
            metric = burnt_area(x)
        return None, (log_x, log_f) '''
        
        Ns = np.rint(max_bound - min_bound)
        #result = opt.brute(burnt_area, ranges=[(min_bound+1, max_bound-1)], Ns = Ns, disp=True)
        #return result, (log_x, log_f)

        result = opt.minimize_scalar(burnt_area, bounds=(min_bound, max_bound-1), method='bounded')
        if result.success:
            print(f"Between {self.current_time} and {max_bound} the optimal {self.numSprays + 1} th spray should be made at {result.x}")
            return result.x, (log_x, log_f)
        else:
            return None, (log_x, log_f)


    




        



    

