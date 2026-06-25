import numpy as np
import time as time

from wildfire import wildfire
from src.agent import Agent as Agent 
from src.optimizer import Optimizer
from src.baseClasses import *
from src.utils import *
from src.timeOptimizer import TimeOptimizer
from src.wind import default_u0, get_asset_value_map

np.random.seed(1234)

#######
# DEFINE CONSTANTS

kappa = 1.
eps = 3e-1
alpha = 1e-3 #### make convection stronger.
q = 1.
x_min, x_max, Nx = -100, 100, 128
y_min, y_max, Ny = -100, 100, 128
time_step = 10
num_trials = 30
tol = 1e-3
gridDim = (64, 64)
fuel_properties = {"forest_beta":0.9, "forest_u":3.5, "shrub_beta":0.45, "shrub_u":3.0, "grass_beta":0.2, "grass_u":2.5}
# ~~~~

# property, mean wind direction or Gaussian std, standard deviation in perturbations, wind amplitude or Gaussian height
varying_wind = ["wind", np.pi/4, np.pi/2, 1.5]
varying_position = ["position", 5e-3, 10, 6.]
save = [False]
numPoints = 11      # height of water drop
shift= 8            # width of water drop 
drop_volume = 4     # volume of water dropped : controls the reduction in fire temperature

###### 
# DEFINE CHANGING WIND FUNCTIONS 
def default_V(wind_amplitude):  
    return lambda x,y,t:  (wind_amplitude*np.cos(np.pi/4)+x*0 , wind_amplitude*np.sin(np.pi/4)+x*0)  

def changing_wind(wind_amplitude):
    def wind_func(x,y,t):
        if (t < 30):
            return (wind_amplitude*np.cos(np.pi/4)+x*0 , wind_amplitude*np.sin(np.pi/4)+x*0) 
        else:
            return (wind_amplitude + 0*x , 0*y) 
    return wind_func

#####
# SETUP TRIALS FOR DIFFERENT WIND MAGNITUDES, WITH TIME OPTIMIZATION (CONSTANT WIND)
winds = [0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.50, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]

""" 
for (i, wind) in enumerate(winds):
    try:
        t1 = time.time()
        wind_func = default_V(wind)
        agent = Agent(kappa, eps, alpha, q, x_min, x_max, Nx, y_min, y_max, Ny, dt=0.1, time_step=10, num_trials=num_trials, tol=tol, gridDim=gridDim, 
        fuel_properties=fuel_properties, default_wind=wind_func, default_u0=default_u0, get_asset_value_map=get_asset_value_map)

        timeOptimizer = TimeOptimizer(agent, end_time=60, assetMapFunc=get_asset_value_map, min_time=10, maxSprays=4)
        timeOptimizer.first_step_and_spray(varying_position, numPoints, shift, drop_volume, save)
        optimal_times, (_, _) = timeOptimizer.global_bayesian_opt(numPoints, shift, drop_volume, save, asset_weight=10, total_time=70)
        delta_2, delta_3, delta_4 = optimal_times.x
        spray2 = 20 + delta_2 
        spray3 = spray_2 + 10 + delta_3
        spray4 = spray3 + 10 + delta_4

        timeOptimizer.step_and_optimize(spray2, numPoints, shift, drop_volume, save)
        timeOptimizer.step_and_optimize(spray3, numPoints, shift, drop_volume, save)
        timeOptimizer.step_and_optimize(spray4, numPoints, shift, drop_volume, save)
        riskFinal = timeOptimizer.step_noOptimize(time=70, save=save)
        t2 = time.time()

        np.save(f"new_data2/riskMaps/constant_wind={wind:.2f}_constant_schedule.npy", riskFinal)
        np.save(f"new_data2/riskMaps/constant_wind={wind:.2f}_constant_schedule_u_pc.npy", timeOptimizer.u_pcs[-1])
        areas, assets = timeOptimizer.getBurnMetrics()

        np.savez(f"new_data2/metrics/constant_constant_wind_{wind:.2f}.npz",
            wind= wind, areas= areas, assets= assets,
            schedule= [spray2, spray3, spray4],
            time_taken= t2 - t1)
        print(f"Trial Done for wind={wind}")

    except Exception as e:
        print(f"Failed trial for wind={wind}: {e}")
        continue
"""


#####
# SETUP TRIALS FOR DIFFERENT WIND MAGNITUDES, WITH TIME OPTIMIZATION (CHANGING WIND)
print("Starting Trials for Constant Wind...")
for (i, wind) in enumerate(winds):
    try:
        t1 = time.time()
        wind_func = default_V(wind)
        agent = Agent(kappa, eps, alpha, q, x_min, x_max, Nx, y_min, y_max, Ny, dt=0.1, time_step=10, num_trials=num_trials, tol=tol, gridDim=gridDim, 
        fuel_properties=fuel_properties, default_wind=wind_func, default_u0=default_u0, get_asset_value_map=get_asset_value_map)

        timeOptimizer = TimeOptimizer(agent, end_time=60, assetMapFunc=get_asset_value_map, min_time=10, maxSprays=4)
        timeOptimizer.first_step_and_spray(varying_position, numPoints, shift, drop_volume, save)
        optimal_times, (_, _) = timeOptimizer.global_bayesian_opt(numPoints, shift, drop_volume, save, asset_weight=10, total_time=70)
        delta_2, delta_3, delta_4 = optimal_times.x
        spray2 = np.clip(20 + delta_2 , a_min=20, a_max=40)
        spray3 = np.clip(spray2 + 10 + delta_3, a_min=30, a_max=50)
        spray4 = np.clip(spray3 + 10 + delta_4, a_min=40, a_max=60)

        timeOptimizer.step_and_optimize(spray2, numPoints, shift, drop_volume, save)
        timeOptimizer.step_and_optimize(spray3, numPoints, shift, drop_volume, save)
        timeOptimizer.step_and_optimize(spray4, numPoints, shift, drop_volume, save)
        riskFinal = timeOptimizer.step_noOptimize(time=70, save=save)
        t2 = time.time()

        np.save(f"new_data2/riskMaps/constant_wind={wind:.2f}_optimized_schedule.npy", riskFinal)
        np.save(f"new_data2/riskMaps/constant_wind={wind:.2f}_optimized_schedule_u_pc.npy", timeOptimizer.u_pcs[-1])
        areas, assets = timeOptimizer.getBurnMetrics()
    
        np.savez(f"new_data2/metrics/optimized_constant_wind_{wind:.2f}.npz",
            wind= wind, areas= areas, assets= assets,
            schedule= [spray2, spray3, spray4],
            time_taken= t2 - t1)
        print(f"Trial Done for wind={wind}")

    except Exception as e:
        print(f"Failed trial for wind={wind}: {e}")
        continue
    
print("All Trials Done!") 




#####
# SETUP TRIALS FOR DIFFERENT WIND MAGNITUDES, NO TIME OPTIMIZATION
"""
winds = np.linspace(0.6, 2.0, num=14)
spray2, spray3, spray4 = 20, 30, 40
min_time, end_time = 10, 70
data = np.zeros((len(winds), 3, num_trials))

t1 = time.time()
for (i,wind) in enumerate(winds):
    wind_func = default_V(wind)
    agent = Agent(kappa, eps, alpha, q, x_min, x_max, Nx, y_min, y_max, Ny, dt=0.1, time_step=10, num_trials=num_trials, tol=tol, gridDim=gridDim, 
    fuel_properties=fuel_properties, default_wind=wind_func, default_u0=default_u0, get_asset_value_map=get_asset_value_map)

    timeOptimizer = TimeOptimizer(agent, end_time=end_time, assetMapFunc=get_asset_value_map, min_time=min_time, maxSprays=4)
    timeOptimizer.first_step_and_spray(varying_position, numPoints, shift, drop_volume, save)
    timeOptimizer.step_and_optimize(spray2, numPoints, shift, drop_volume, save)
    timeOptimizer.step_and_optimize(spray3, numPoints, shift, drop_volume, save)
    timeOptimizer.step_and_optimize(spray4, numPoints, shift, drop_volume, save)
    riskFinal = timeOptimizer.step_noOptimize(time=70, save=save)
    np.save(f"data/riskMaps/constant_wind={wind:.2f}_constant_schedule.npy", riskFinal)

    areas, assets = timeOptimizer.getBurnMetrics()
    data[i, 0, :] = wind
    data[i, 1, :] = areas
    data[i, 2, :] = assets
    print(f"Trial Done for wind={wind}")
t2 = time.time()

np.save("data/metrics_constant_wind_constant_schedule.npy", data)
print(f"Total time taken for constant schedule trials : {t2-t1}")
"""

