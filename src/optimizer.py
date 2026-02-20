import scipy.optimize as opt
from wildfire import wildfire
import numpy as np
import matplotlib.pyplot as plt

class Optimizer:
    def __init__(self, probabilisticMap, tempField):
        self.probMap = probabilisticMap
        self.risk_index = self.probMap.risk_index
        self.tempField = tempField

        dx = (self.probMap.modelParams.xmax - self.probMap.modelParams.xmin) / self.probMap.modelParams.Nx
        dy = (self.probMap.modelParams.ymax - self.probMap.modelParams.ymin) / self.probMap.modelParams.Ny

        x_num , y_num  = self.probMap.gridDim
        self.x_scaleFactor = self.probMap.modelParams.Nx // x_num
        self.y_scaleFactor = self.probMap.modelParams.Ny // y_num

        self.dx = self.x_scaleFactor * dx
        self.dy = self.y_scaleFactor * dy
    

    def grad_riskmap(self):
        # since we can only control the u_pc (spray of retardent) at grid points, lets consider the gradient at only grid points using finite differences
        # calculate gradient using second order centered finite differences

        temp_avg = np.mean(self.tempField, axis=0)
        temp_avg = temp_avg.reshape(self.probMap.gridDim[0], self.x_scaleFactor, self.probMap.gridDim[1], self.y_scaleFactor).sum(axis=(1,3)) / (self.x_scaleFactor * self.y_scaleFactor)

        risk_tuple = np.gradient(self.risk_index, self.dx, self.dy, edge_order=1) 
        temp_tuple = np.gradient(temp_avg, self.dx, self.dy, edge_order=1) 
        
        x_num, y_num = np.shape(self.risk_index)
        gradient = np.zeros((x_num,y_num,2))
        for i in range(x_num):
            for j in range(y_num):
                gradient[i,j,0]= (1*risk_tuple[0][i,j] + 1*temp_tuple[0][i,j])/2
                gradient[i,j,1] = (1*risk_tuple[0][i,j] + 1*temp_tuple[1][i,j])/2
        
        self.gradient = gradient # gradient is now (gridDim, 2) np.array
        self.temp_field = temp_avg
        return gradient
    
    def get_wind_vec(self, i, j, time=0):
        wind_vec = self.probMap.expParams.default_wind(i, j, time) 
        return np.array([wind_vec])
    
    def optimized_calculate_phi(self, asset_map, time_point):

        gradient = self.grad_riskmap() 
        risk = self.risk_index

        # have to reshape asset map to risk map dims
        asset_map_reshaped = asset_map.reshape(self.probMap.gridDim[0], self.x_scaleFactor, self.probMap.gridDim[1], self.y_scaleFactor).sum(axis=(1,3)) / (self.x_scaleFactor * self.y_scaleFactor)
        self.asset_map = asset_map_reshaped 
        temp_field = self.temp_field

        idx_nonzero_asset = np.where( self.asset_map != 0)
        asset_x = np.asarray(idx_nonzero_asset[0], dtype=np.int32) # (n_assets, )
        asset_y = np.asarray(idx_nonzero_asset[1], dtype=np.int32)  # (n_assets, )
        A = np.stack([asset_x, asset_y], axis=1) # (n_assets, 2) array holding all asset positions
        asset_vals =  asset_map_reshaped[asset_x, asset_y]

        dx, dy = self.dx, self.dy
        scale = np.array([dx, dy], dtype=np.float64)

        phi = np.zeros_like(asset_map_reshaped)
        x_grid, y_grid = np.shape(phi)

        X, Y = np.meshgrid(np.arange(x_grid)*dx, np.arange(y_grid)*dy, indexing="ij")
        wind_tuple = self.probMap.expParams.default_wind(X, Y, time_point)
        wind_x, wind_y = wind_tuple[0], wind_tuple[1]
        # wind = np.stack([wind_x, wind_y], axis=1) # (2, x_grid, y_grid) array holding the wind vector at each grid-point.
        wind_norms = np.hypot(wind_x, wind_y) + 1e-12 # (x_grid, y_grid) array holding the wind vector at each grid-point.

        for i in range(x_grid):
            for j in range(y_grid):
                grad = -gradient[i, j].astype(np.float64) # heat flow is negative of temp gradient.
                gx, gy = grad[0], grad[1]
                abs_g = np.hypot(gx, gy)
                if abs_g < 1e-8:
                    phi[i, j] = 0.0 # if abs-grad is 0, risk map will be set to 0 by formula anyways, so avoid extra computation.
                    continue
                
                distance_vec = (A - np.array([i, j], dtype=np.float64)) * scale # (n_assets,2) array
                dist_x, dist_y = distance_vec[:,0], distance_vec[:,1]
                dist_squared = dist_x*dist_x + dist_y*dist_y
                dist = np.sqrt(dist_squared + 1e-4) # (n_assets,) vector holding distance from current point to all assets

                # wind allignment
                wx, wy = wind_x[i, j] , wind_y[i, j]
                w_norm = wind_norms[i,j]
                cos_w = (dist_x*wx + dist_y*wy) / (dist * w_norm) # (n_assets,) vector holding cosine allignemts to every asset
                # gradient allignemnt
                cos_g = (dist_x*gx + dist_y*gy) / (dist * abs_g)

                angle_avg =  0.5 * (cos_w + cos_g)
                # weights = np.clip(angle_avg, a_min=0, a_max=None)
                contribution = angle_avg  / (dist_squared + 1e-4)
                sum_term = np.sum(contribution)
                
                # also get another term to account for whether point is burning or now, plus distance to asset
                k = 20 # 20 closest asset points
                dist_inverse = (1 / (np.mean(np.sort(dist_squared)[:k]) + 1e-4)) 
                risk_val = risk[i,j] * asset_map_reshaped[i,j] # weigh by risk at assets, doesn't matter if not an asset
                temp_contribution = risk_val * dist_inverse
                w = .1

                phi[i,j] = w*(risk_val * temp_contribution) + (abs_g * sum_term)
        
        phi = np.abs(phi)
        self.phi = phi
        return phi

    def calculate_phi(self, asset_map, time_point):

        gradient = self.grad_riskmap() 
        dx = self.dx
        dy = self.dy
        self.asset_map = asset_map

        idx_nonzero_asset = np.where(asset_map != 0)
        
        phi = np.zeros_like(asset_map)
        x_grid, y_grid = np.shape(phi)

        for i in range(x_grid):
            for j in range(y_grid):
                grad = -1 * gradient[i,j] # gradient at that point, use negative because heat flows in the negative gradient direction.
                sum_term = 0
                current_pos = np.array([i,j])
                abs_gradient = np.linalg.norm(grad)

                for idx in range(len(idx_nonzero_asset[0])):
                    asset_pos = np.array([idx_nonzero_asset[0][idx], idx_nonzero_asset[1][idx]])
                    distance_vec = (asset_pos - current_pos) * (dx,dy)
                    dist = np.linalg.norm(distance_vec)       # get the 2 norm distance 
                    wind_vec = self.get_wind_vec(i, j, time_point).ravel()

                    if (dist != 0):
                        ### TRYING WITH WIND ALIGNMENT INSTEAD OF GRADIENT ALIGNMENT
                        cos_theta_wind = np.dot(distance_vec.ravel(), wind_vec) / (dist * np.linalg.norm(wind_vec))
                        cos_theta_grad =  (np.dot(grad, distance_vec)) / ((dist * abs_gradient) + 1e-3)

                        avg_theta = cos_theta_wind   #  0.5 * (cos_theta_grad + cos_theta_wind)
                        sum_term += (asset_map[asset_pos[0], asset_pos[1]] * max(0,avg_theta) / dist**2 )
        
                phi[i,j] = (abs_gradient  * sum_term)  

        # Dirichlet BC creates artifacts in gradient on edges, so discard boundary rows/cols.
        pad = 1
        phi[:pad, :] = 0
        phi[-pad:, :] = 0
        phi[:, :pad] = 0
        phi[:, -pad:] = 0
        self.phi = phi
        return phi, phi_wind_field
    
    def get_optimal_point(self):

        # sort the array once, and get maxima values from that.
        phi_sorted = np.argsort(self.phi.ravel())
        phi_shape = np.shape(self.phi)
        ignition_temp = self.probMap.u_pc

        maxima = 1
        optimal_point_idx = phi_sorted[-maxima] # identify indices
        idx_x, idx_y = np.unravel_index(optimal_point_idx, phi_shape)
        idx_x_scaled, idx_y_scaled = int(idx_x * self.x_scaleFactor) , int(idx_y * self.y_scaleFactor)

        ##### NOT DOING RIGHT NOW ########check if point (scaled to larger map) has already been sprayed. 
        # If so, pick the next maxima point and so on.
        ignition_at_current_point = ignition_temp[idx_x_scaled, idx_y_scaled]
        while False:
            maxima = maxima + 1                             # move to the next largest value.
            optimal_point_idx = phi_sorted[-maxima] 
            idx_x, idx_y = np.unravel_index(optimal_point_idx, phi_shape)
            idx_x_scaled, idx_y_scaled = int(idx_x * self.x_scaleFactor) , int(idx_y * self.y_scaleFactor)
            ignition_at_current_point = ignition_temp[idx_x_scaled, idx_y_scaled]
        return idx_x, idx_y                                 # return the point with largest phi-val, s.t not-yet-sprayed constraint.
    
    def get_initial_guess(self, num_points, shift, time_point):
        """ function to get optimal spraying location and an initial guess for the spraying angle alpha"""

        idx_x, idx_y = self.get_optimal_point()
        grad_raw = self.gradient[idx_x, idx_y] 
        grad = -1*grad_raw / np.linalg.norm(grad_raw)
        theta_shift = (np.arctan2(grad[0], grad[1]) + 2*np.pi) % (2*np.pi) # angle in between 0 to 2pi, from positive x-axis

        wind_x, wind_y = self.probMap.expParams.default_wind(idx_x, idx_y, time_point)
        theta_wind = (np.arctan2(wind_y, wind_x) + 2*np.pi) % (2*np.pi)

        avg_angle = (theta_shift + theta_wind)/2

        # convert indices from gridDim to full Map dimensions ---> do this better, with the fully correct conversion + correct spraying order.
        idx_x = int(idx_x * self.x_scaleFactor)
        idx_y = int(idx_y * self.y_scaleFactor)

        return (idx_x, idx_y), avg_angle

    def compute_shift_of_maxima(self, theta_shift, idx_x, idx_y):
        risk_idx = self.risk_index
        risk_val_at_currentPoint = risk_idx[idx_x, idx_y]
        shift_vec = np.array([int(np.rint(np.sin(theta_shift))), int(np.rint(np.cos(theta_shift)))])
        while(risk_val_at_currentPoint >= 1e-3):
            idx_x = idx_x + shift_vec[0]
            idx_y = idx_y + shift_vec[1]
            risk_val_at_currentPoint = risk_idx[idx_x, idx_y]
            print("point shifted because non-zero risk")
        
        return idx_x, idx_y    
    
   