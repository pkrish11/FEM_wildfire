import scipy.optimize as opt
import numpy as np
import matplotlib.pyplot as plt
import skimage.draw as draw
from scipy.ndimage import zoom, gaussian_filter
from itertools import product

def get_crns(num_fields_total, num_fields_wanted):
    crns = []
    while (len(crns) < num_fields_wanted):
        rand = np.random.randint(low=0, high=num_fields_total)
        if rand not in crns:
            crns.append(rand)
    crns = np.asarray(crns)
    return crns

def get_cvar_value(alpha, asset_map, fuel_fields, asset_weight):
    burn_mask = (fuel_fields <= 1e-3) # get boolean mask (trials, Nx, Ny) sized, of wherever DOF has been burnt
    metrics = np.zeros(burn_mask.shape[0])
    for i in range(burn_mask.shape[0]):
        smoothed_burn = gaussian_filter(burn_mask[i, :, :], sigma=1)
        weighted_metric = np.sum(smoothed_burn * np.exp(asset_map * asset_weight), axis=(0,1))
        metrics[i] = weighted_metric
    
    y = np.sort(metrics)
    k = int(np.ceil(alpha * len(y))) - 1  
    tail = y[k:]
    cVar = tail.mean()

    return cVar


def reshape_map(assetMap, riskMap):
    Nx, Ny = int(assetMap.shape[0] // riskMap.shape[0]) , int(assetMap.shape[1] // riskMap.shape[1])
    assetMap_re = assetMap.reshape(riskMap.shape[0], Nx, riskMap.shape[1], Ny).sum(axis=(1,3)) / (Nx * Ny) # reshaped risk map
    return assetMap_re

def get_subset(x0, grid_size, step, start_time, min_time, end_time):
    x1 = np.arange(x0[0]-grid_size, x0[0]+grid_size, step=step) ## get 1d arrays imposing only bounds on each spray time.
    x2 = np.arange(x0[1]-grid_size, x0[1]+grid_size, step=step)
    x3 = np.arange(x0[2]-grid_size, x0[2]+grid_size, step=step)
    x4 = np.arange(x0[3]-grid_size, x0[3]+grid_size, step=step)

    grid = np.array(list(product(x1, x2, x3, x4)))
    lb, ub, A = get_constraint_matrix(start_time, min_time, end_time)
    X = A @ grid.T
    mask = (X >= lb[:, None]) & (X <= ub[:, None])  # (4,num_points) sized mask of Boolean values
    feasible_points_mask = mask.all(axis=0) # (num_points, ) sized mask of indices
    feasible_set = grid[feasible_points_mask]

    return feasible_set

def get_feasible_set(start_time, min_time, end_time, step=5):
    """
    method to get feasible set of points, in integer discretizations. will also print number of points.
    assumes 4 sprays.
    step equals the size of grid to check, default is 5.
    """
    x1 = np.arange(min_time, (end_time-(3*min_time))+1, step=step) ## get 1d arrays imposing only bounds on each spray time.
    x2 = np.arange(2*min_time, (end_time-(2*min_time))+1, step=step)
    x3 = np.arange(3*min_time, (end_time-(1*min_time))+1, step=step)
    x4 = np.arange(4*min_time, end_time+1, step=step)

    grid = np.array(list(product(x1, x2, x3, x4)))
    lb, ub, A = get_constraint_matrix(start_time, min_time, end_time)
    X = A @ grid.T
    mask = (X >= lb[:, None]) & (X <= ub[:, None])  # (4,num_points) sized mask of Boolean values
    feasible_points_mask = mask.all(axis=0) # (num_points, ) sized mask of indices
    feasible_set = grid[feasible_points_mask]

    return feasible_set

def get_constraint_matrix(start_time, min_time, end_time, dim=4):
    """ method to return the linear constraints matrix and upper/lower bounds, as np.arrays, for 4 sprays."""
    lb = np.array([start_time, min_time, min_time, min_time, -np.inf])
    ub = np.array([np.inf, np.inf, np.inf, np.inf, end_time])
    matrix = np.eye(N=5, M=4)
    matrix[1,0], matrix[2,1], matrix[3,2] = -1, -1, -1
    matrix[-1,-1] = 1
    
    if dim==3:
        lb = np.array([start_time*2, min_time, min_time, -np.inf])
        ub = np.array([np.inf, np.inf, np.inf, end_time])
        matrix = np.eye(N=4, M=3)
        matrix[1,0], matrix[2,1], matrix[3,2] = -1, -1, 1
    
    return lb, ub, matrix


def spray_in_rectangle(ignition_temp, fire_fields, idx_x, idx_y, num_points, shift, theta_shift, drop_vol):

    theta_spray = theta_shift + (np.pi) # spray towards fire, not away.

    theta_spray_plus = (theta_spray + (np.pi/2))% (2*np.pi)
    theta_spray_minus =  (theta_spray - (np.pi/2))% (2*np.pi)

    top_left = find_vertex(idx_x, idx_y, theta_spray_plus, num_points)
    bottom_left = find_vertex(idx_x, idx_y, theta_spray_minus, num_points)
    top_right = find_vertex(top_left[0], top_left[1], theta_spray, shift)
    bottom_right = find_vertex(bottom_left[0], bottom_left[1], theta_spray, shift)

    vertices = np.column_stack((top_left, top_right, bottom_right, bottom_left))
    x_indices_polygon= vertices[0]
    y_indices_polygon= vertices[1]
    
    rr, cc = draw.polygon(x_indices_polygon, y_indices_polygon, shape=ignition_temp.shape) 

    ignition_temp, fire_fields = compute_and_spray(ignition_temp, fire_fields, rr, cc, drop_vol)
    
    return ignition_temp, fire_fields

def compute_and_spray(ignition_temp, fire_fields, rr, cc, drop_vol):

    pre_spray = np.copy(fire_fields)
    coolDown = compute_cooldown(fire_fields, rr, cc, drop_vol)
    spray = np.where((fire_fields[:, rr, cc]-coolDown)>= 0,  (fire_fields[:, rr, cc]-coolDown), 0)
    fire_fields[:, rr, cc] = spray

    # say constant small increase in u_pc everywhere spray is made.
    increase_upc = 5
    amt_excess_spray = np.where((pre_spray[:, rr, cc]-coolDown) <= 0, increase_upc, 0)
    amt_excess_spray = np.clip(np.mean(amt_excess_spray, axis=(0)), a_min=0, a_max=10) # ignition thereshold can not exceed 10 for whatever fuel is used.
    
    ignition_temp[rr, cc] += amt_excess_spray # update u_pc_map

    return ignition_temp, fire_fields

def compute_cooldown(fire_fields, rr, cc, drop_vol):
    # Define constants that will determine the amt of change in temp
    drop_volume = drop_vol # total volume drop, in m^3

    numDofs = np.shape(rr)[0] # number of dofs being sprayed
    c_water = 4100 # Joules per kg per kelvin
    p_water = 1000 # kg per m^3
    water_init = 288 # assumer water starts out at 15Celcius, 288 Kelvin
    DeltaT_water = 373 - 288 # water boils at 100 C, 373 K
    L_water = (2260)*(1e3) # latent heat, in Joules/kg
    T_inf = 300
    c_fuel = 1000
    p_fuel = 100
   # t_0_model = 8400 # hardcoded, to approximately 7200 seconds for now
   # k = 0.1 # hardcoded for now.
    eps = 0.3
    change_per_DOF = (p_water * drop_volume) * ((c_water * DeltaT_water) + L_water) / (numDofs * (c_fuel * p_fuel) * T_inf * eps)

    # print(f"The change in non-dimensional temperature per DOF is {change_per_DOF}")
    return change_per_DOF

def find_vertex(idx_x, idx_y, theta, length):
    Delta_sin= length * np.sin(theta)
    Delta_cos = length * np.cos(theta)
    idx_x_new = idx_x + Delta_sin
    idx_y_new = idx_y + Delta_cos
    return np.array([idx_x_new, idx_y_new])




