from .utils import *

def grid_search(f, start_time, min_time, end_time):
    
    coarseness = 9
    feasible_set = get_feasible_set(start_time, min_time, end_time, step=coarseness)
    print(f"First coarse search evaluates over : {feasible_set.shape[0]}")
    args, func_vals = [], []
    args_1, func_vals_1 = minimize(f, feasible_set)

    print("Starting fine search.")
    for i in range(len(args_1)):
        point = args_1[i]
        new_set = get_subset(point, grid_size=2, step=2, start_time=start_time, min_time=min_time,
                             end_time=end_time)
        args_new, vals_new = minimize(f, new_set)
        args.extend(args_new)
        func_vals.extend(vals_new)
    
    minimum = args[np.argsort(np.asarray(func_vals))[0]]

   #  print(args_1, func_vals_1)

    return args, func_vals, minimum


def minimize(f, feasible_set):
    func_vals = np.zeros(feasible_set.shape[0])

    for i in range(feasible_set.shape[0]):
        point = feasible_set[i] # (4,) sized array
        val = f(point)
        func_vals[i] = val
        # print(f"val is {point} and function is {val}")
    
    sorted_indices = np.argsort(func_vals)
    min_val, min2_val = feasible_set[sorted_indices[0]] , feasible_set[sorted_indices[1]]
    args = [min_val, min2_val]
    func_vals = [func_vals[sorted_indices[0]], func_vals[sorted_indices[1]]]
    return args, func_vals
