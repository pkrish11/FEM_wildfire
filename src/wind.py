import numpy as np

def default_V(x,y,t):  
    wind_amplitude = 1.57
    wind = (wind_amplitude*np.cos(np.pi/4)+x*0 , wind_amplitude*np.sin(np.pi/4)+x*0)        #### wind is 0.5, STILL IN NW DIRECTION.
    return wind 

def changing_wind(x,y,t):
    wind_amplitude = 1.55
    if (t < 30):
        return (wind_amplitude*np.cos(np.pi/4)+x*0 , wind_amplitude*np.sin(np.pi/4)+x*0) #### WIND IN NW DIRECTION.
    else:
        return (wind_amplitude + 0*x , 0*y) ### WIND IN WEST DIRECTION

def default_u0(x,y):
    return (6*np.exp(-5e-3 * ((x+30)**2 + (y+30)**2)))

def get_asset_value_map(fuel_init, u_pc_init): # define asset map on initial fuel field, so now u_pc and fuel_field of asset are also accounted for.
    asset_value_map = np.zeros_like(fuel_init)
    # set u_pc of houses to be higher than forest cover, but fuel fraction lower, so they burn out quickly.
    x_num, y_num = np.shape(fuel_init)
    asset_size = 8

    x_asset, y_asset = (2*x_num//4)+20, (2*y_num//4)+20
    asset_value_map[x_asset-asset_size:x_asset+asset_size,  y_asset-asset_size : y_asset+asset_size] = 1
    fuel_init[x_asset-asset_size:x_asset+asset_size,  y_asset-asset_size : y_asset+asset_size] = 0.7
    u_pc_init[x_asset-asset_size:x_asset+asset_size,  y_asset-asset_size : y_asset+asset_size] = 3.0

    # asset 2, slightly below 45 degree path
    x_asset, y_asset = (2*x_num//4)-10, (2*y_num//4)+20
    asset_value_map[x_asset-asset_size:x_asset+asset_size,  y_asset-asset_size : y_asset+asset_size] = 1
    fuel_init[x_asset-asset_size:x_asset+asset_size,  y_asset-asset_size : y_asset+asset_size] = 0.7
    u_pc_init[x_asset-asset_size:x_asset+asset_size,  y_asset-asset_size : y_asset+asset_size] = 3.0

    return asset_value_map, fuel_init, u_pc_init
