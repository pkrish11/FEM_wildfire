import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import zoom

"""
function to plot initial fire(2d and 3d), u_pc field, and fuel domain (with assets overlayed). 
Also overlayed wind on 2d initial fire field.
Takes x_min, x_max, Nx, y_min, y_max, Ny, getAsset func, fuel_properties.
"""
def plot_initial_domain(x_min, x_max, Nx, y_min, y_max, Ny, getAsset, fuel_properties, wind_field, default_u0):
    X, Y = np.meshgrid(np.linspace(x_min, x_max, Nx), np.linspace(y_min, y_max, Ny))
    default_b0, default_u_pc = get_default_domain(fuel_properties, x_min, x_max, y_min, y_max, Nx, Ny)
    asset_map = getAsset(np.zeros((int(Ny//2), int(Nx/2))))
    asset_map = zoom(asset_map, zoom=2, order=1) # zoom asset map to fit domain.
    
    # make figure
    fig = plt.figure(figsize=(12,5))
    ax2 = fig.add_subplot(1, 2, 1)
    ax3 = fig.add_subplot(1, 2, 2)
    #ax4 = fig.add_subplot(1, 3, 3)
    fig.tight_layout()

    # add 2d fire field
    im = ax2.imshow(default_u0(X,Y), extent=(x_min, x_max, y_min, y_max), origin='lower')
    cmap = fig.colorbar(im)
    cmap.set_label("Nondimensional Temperature", fontsize=15)
    step = 12
    ax2.quiver(X[::step, ::step], Y[::step, ::step], wind_field(X,Y,0)[0][::step, ::step], 
                    wind_field(X,Y,0)[1][::step, ::step], color='white', alpha=0.3, scale=70)
    ax2.imshow(asset_map, cmap='gray', origin='lower', alpha=0.3, extent=(x_min, x_max, y_min, y_max)) # overlay asset map
    ax2.set_title("Initial Fire and Wind Field", fontsize=20)

    # add initial fuel field
    im2 = ax3.imshow(default_b0, extent=(x_min, x_max, y_min, y_max), origin='lower')
    # cmap2 = fig.colorbar(im2)
    ax3.imshow(asset_map, cmap='gray', origin='lower', alpha=0.3, extent=(x_min, x_max, y_min, y_max)) # overlay asset map
    ax3.text(-50, -25, "Forest Cover\n $\\beta=0.9$ \n $u_{pc}=3.5$",color='white',fontsize=15,ha='center',va='center')
    ax3.text(50, -70, "Shrub Cover\n $\\beta=0.45$\n $u_{pc}=3.0$",color='white',fontsize=15,ha='center',va='center')
    ax3.text(50, 70, "Grass Cover\n $\\beta=0.2$ \n $u_{pc}=2.5$",color='white',fontsize=15,ha='center',va='center')
    ax3.text(25,0, "Assets", color='white', fontsize=14, ha='center', va='center')
    ax3.set_title("Fuel Fraction and Ignition Threshold Distribution", fontsize=20)

    axes = [ax2, ax3]
    for ax in axes:
        ax.set_xlabel("X", fontsize=15)
        ax.set_ylabel("Y", fontsize=15)
        ax.set_xticks([x_min, 0, x_max])
        ax.set_yticks([y_min, 0, y_max])

    """# add u_pc field
    im3 = ax4.imshow(default_u_pc, extent=(x_min, x_max, y_min, y_max), origin='lower')
    cmap3 = fig.colorbar(im3)
    ax4.imshow(asset_map, cmap='gray', origin='lower', alpha=0.3, extent=(x_min, x_max, y_min, y_max)) # overlay asset map
    ax4.set_title("Ignition thereshold over domain")
    ax4.set_xticks([x_min, 0, x_max])
    ax4.set_yticks([y_min, 0, y_max]) """ 
    return fig

    

"""
function to plot evolution of risk-map and tempField over time, with assets and wind overlayed.
on-temp fields, also show the u_pc spray overlays.
"""
def plot_evolution(risk_maps, temp_fields, assetMapfunc, params, wind_field, u_pc_fields):
    num_time_points = len(risk_maps)
    fig, axes = plt.subplots(2, num_time_points, figsize=(5*num_time_points, 10))
    x_min, x_max, y_min, y_max, Nx, Ny, time = params
    X, Y = np.meshgrid(np.linspace(x_min, x_max, Nx), np.linspace(y_min, y_max, Ny))
    asset_map = assetMapfunc(risk_maps[0])
    
    for i in range(num_time_points):
        ax1 = axes[i, 0]
        ax2 = axes[i, 1]

        im1 = ax1.imshow(risk_maps[i], extent=(x_min, x_max, y_min, y_max), origin='lower')
        fig.colorbar(im1, ax=ax1)
        step = 12
        ax1.quiver(X[::step, ::step], Y[::step, ::step], wind_field(X,Y,time[i])[0][::step, ::step], 
                                wind_field(X,Y,time[i])[1][::step, ::step], color='grey', scale=50)
        ax1.imshow(asset_map, cmap='gray', origin='lower', alpha=0.3, extent=(x_min, x_max, y_min, y_max)) # overlay asset map
        ax1.set_title(f"Risk Map at time {time[i]}")

        im2 = ax2.imshow(np.mean(temp_fields[i], axis=0), extent=(x_min, x_max, y_min, y_max), origin='lower')
        fig.colorbar(im2, ax=ax2)
        # ax2.quiver(X[::step, ::step], Y[::step, ::step], wind_field(X,Y,time[i])[0][::step, ::step], 
        #                        wind_field(X,Y,time[i])[1][::step, ::step], color='grey', scale=50)
        ax2.imshow(asset_map, cmap='gray', origin='lower', alpha=0.2, extent=(x_min, x_max, y_min, y_max)) # overlay asset map

        upcfield = u_pc_fields[i]
        u_pc_overlay = np.where(upcfield > 4., 1, np.nan) # only show nonzero u_pc values in overlay
        ax2.imshow(u_pc_overlay, extent=(x_min, x_max, y_min, y_max), origin='lower', alpha=0.5, cmap="Blues") # overlay u_pc field
        ax2.set_title(f"Mean Temperature Field at time {time[i]}")
    
    return fig


def get_default_domain(fuel_properties, x_min, x_max, y_min, y_max, Nx, Ny):
    # returns the default domain with 3 materials, forest on left half and grass/shurbs on right half
    # for fuel we want to return a function that can interpolate on X,Y

    forest_beta =fuel_properties["forest_beta"]
    grass_beta = fuel_properties["grass_beta"]
    shrub_beta = fuel_properties["shrub_beta"]
    xmid = (x_min + x_max) // 2
    ymid = (y_min + y_max) // 2

    def b0(x,y):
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
    
    x_range = np.linspace(x_min, x_max, Nx)
    y_range = np.linspace(y_min, y_max, Ny)
    X, Y = np.meshgrid(x_range, y_range)
    B= b0(X,Y)
    u_pc = np.zeros_like(B)
    u_pc[B==forest_beta] = fuel_properties["forest_u"]
    u_pc[B==grass_beta] = fuel_properties["grass_u"]
    u_pc[B==shrub_beta] = fuel_properties["shrub_u"]

    return B, u_pc