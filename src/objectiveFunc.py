# src/objectiveFunc.py
import numpy as np
from src.utils import get_cvar_value

# define objective function that can be implemented in parallel ?
def f_pickable(x, agent, current_time, total_time, init_probMap, numPoints, shift, drop_volume, fire_field, u_pc, fuel_field, save, asset_map, asset_weight):
    spray1, spray2, spray3, spray4 = x[0], x[1], x[2], x[3]
    if (current_time - spray1)<=1:
        u_pc1, phi1, fire1 = agent.optimize_standard(init_probMap, numPoints, shift, drop_volume, fire_field, u_pc, fuel_field, save, time=current_time)
        fuel1 = fuel_field
    else:
        risk1, fire1_, fuel1, prob1 = agent.step(fire_field, u_pc, fuel_field, save, init_time=current_time, end_time=spray1) 
        u_pc1, phi1, fire1 = agent.optimize_standard(prob1, numPoints, shift, drop_volume, fire1_, u_pc, fuel1, save,  time=current_time)
    
    # simulate upto spray 2 and make spray
    risk2, fire2_, fuel2, prob2 = agent.step(fire1, u_pc1, fuel1, save, init_time=spray1, end_time=spray2)
    u_pc2, phi2, fire2 = agent.optimize_standard(prob2, numPoints, shift, drop_volume, fire2_, u_pc1, fuel2, save, time=spray2) 

    # simulate upto spray 3 and make spray
    risk3, fire3_, fuel3, prob3 = agent.step(fire2, u_pc2, fuel2, save, init_time=spray2, end_time=spray3)
    u_pc3, phi3, fire3 = agent.optimize_standard(prob3, numPoints, shift, drop_volume, fire3_, u_pc2, fuel3, save, time=spray3)

    # simulate upto spray 4 and make spray
    risk4, fire4_, fuel4, prob4 = agent.step(fire3, u_pc3, fuel3, save, init_time=spray3, end_time=spray4)
    u_pc4, phi4, fire4 = agent.optimize_standard(prob4, numPoints, shift, drop_volume, fire4_, u_pc3, fuel4, save, time=spray4)

    # simulate until end time
    risk5, fire5, fuel5, prob5 = agent.step(fire4, u_pc4, fuel4, save, init_time=spray4, end_time=total_time)
    #smooth_risk = gaussian_filter(risk5, sigma=1)
    #weighted_burnt_area = np.sum(smooth_risk * np.exp(asset_weight*asset_map), axis=(0,1))
    cVar = get_cvar_value(0.8, asset_map, fuel5, asset_weight)

    return cVar 

'''
_AGENT = None
_P = {}  # parameters/static data per worker

def init_worker(agent_ctor, agent_kwargs, static):
    """
#    Runs once per process.
#    agent_ctor: top-level Agent class (or import inside)
#    agent_kwargs: dict of constructor args
#    static: dict containing big arrays + constants
    """
    global _AGENT, _P
    _AGENT = agent_ctor(**agent_kwargs)
    _P = static
    _AGENT.assetMap = _P["asset_map"]

def objective_x(x):
    """
   # Objective for DE: takes only x, uses globals initialized in init_worker.
   # Must return a single float.
    """
    global _AGENT, _P
    agent = _AGENT

    # ensure ints if you use integrality
    spray1, spray2, spray3, spray4 = map(int, x)

    current_time = _P["current_time"]
    total_time   = _P["total_time"]
    init_probMap = _P["init_probMap"]
    numPoints    = _P["numPoints"]
    shift        = _P["shift"]
    drop_volume  = _P["drop_volume"]
    fire_field   = _P["fire_field"]
    u_pc         = _P["u_pc"]
    fuel_field   = _P["fuel_field"]
    save         = _P["save"]
    asset_map    = _P["asset_map"]
    asset_weight = _P["asset_weight"]

    # --- your original logic ---
    if (current_time - spray1) <= 1:
        u_pc1, phi1, fire1 = agent.optimize_standard(
            init_probMap, numPoints, shift, drop_volume,
            fire_field, u_pc, fuel_field, save, time=current_time
        )
        fuel1 = fuel_field
    else:
        risk1, fire1_, fuel1, prob1 = agent.step(
            fire_field, u_pc, fuel_field, save,
            init_time=current_time, end_time=spray1
        )
        u_pc1, phi1, fire1 = agent.optimize_standard(
            prob1, numPoints, shift, drop_volume,
            fire1_, u_pc, fuel1, save, time=current_time
        )

    risk2, fire2_, fuel2, prob2 = agent.step(fire1, u_pc1, fuel1, save, init_time=spray1, end_time=spray2)
    u_pc2, phi2, fire2 = agent.optimize_standard(prob2, numPoints, shift, drop_volume, fire2_, u_pc1, fuel2, save, time=spray2)

    risk3, fire3_, fuel3, prob3 = agent.step(fire2, u_pc2, fuel2, save, init_time=spray2, end_time=spray3)
    u_pc3, phi3, fire3 = agent.optimize_standard(prob3, numPoints, shift, drop_volume, fire3_, u_pc2, fuel3, save, time=spray3)

    risk4, fire4_, fuel4, prob4 = agent.step(fire3, u_pc3, fuel3, save, init_time=spray3, end_time=spray4)
    u_pc4, phi4, fire4 = agent.optimize_standard(prob4, numPoints, shift, drop_volume, fire4_, u_pc3, fuel4, save, time=spray4)

    risk5, fire5, fuel5, prob5 = agent.step(fire4, u_pc4, fuel4, save, init_time=spray4, end_time=total_time)

    cvar = get_cvar_value(0.8, asset_map, fuel5, asset_weight)
    print(f"time is {x} and cVar is {cvar}")
    return float(cvar)

#import numpy as np
# from src.utils import *
'''