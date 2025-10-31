from petsc4py import PETSc
from mpi4py import MPI
import ufl
import numpy as np
from dolfinx import mesh, fem, io, nls, log, io
from dolfinx.fem.petsc import LinearProblem
import time


def create_fuel_funcs(b_initial, V):
    b = fem.Function(V) 
    b.x.array[:] = b_initial
    print("fuel mean, max and min", b.x.array.mean(), b.x.array.max(), b.x.array.min())
    return b

def compute_fuel(uh, last_fuel, u_pc, size, b_initial, q, epsilon, t, tol):
    H_array = 0.5 * (1 + np.tanh((uh.x.array - u_pc)/size*3))
    current_fuel = b_initial * np.exp(-(q/epsilon) * H_array * np.exp(uh.x.array / (1+epsilon*uh.x.array)) * t.val)
    current_fuel = current_fuel.reshape(np.shape(last_fuel))
    nonzero_mask = (last_fuel > tol) # find mask of where previous fuel!=0
    next_fuel = last_fuel.copy()
    next_fuel[nonzero_mask] = current_fuel[nonzero_mask] # apply new values to wherever it isn't equal to 0 earlier.
    return next_fuel

def generate_linear_var_form(u, v2, kappa, dt, W, alpha, u_star):
    # bilinear form
    a = (u*v2 + kappa*ufl.dot(ufl.grad(u),ufl.grad(v2))*dt + v2*ufl.dot(W, ufl.grad(u))*dt + alpha*v2*u*dt) * ufl.dx
    # linear form
    L = u_star*v2 * ufl.dx 
    return a, L 


def generate_H(size, domain, u_star, u_pc):
    width_val = size 
    width = fem.Constant(domain, PETSc.ScalarType(width_val))
    u_pc_const = fem.Constant(domain, PETSc.ScalarType(u_pc))
    H = 0.5 * (1 + ufl.tanh((u_star - (u_pc_const-(width_val/2)))/(width/5)) )
    return H

def generate_nonlinear_var_form(u_star, v, b, u_n, dt, t, epsilon, q, size, u_pc, domain):
    # nonlinear variational form
    H = generate_H(size, domain, u_star, u_pc)
    u_term = ( u_star / (1+epsilon*u_star) ) 
    f = b * H * ufl.exp(-H* (epsilon/q) * ufl.exp(u_term)* t.fem_const + u_term) # nonlinear forcing term
    # nonlinear reaction variational form
    F = (u_star*v - dt*v*f - u_n*v) * ufl.dx
    return F

def setup_wind_vector(V):
    # makes and returns a ufl.vector object, with the wind field defined on the space V
    Wx, Wy = fem.Function(V), fem.Function(V)
    Wx.interpolate(lambda x: np.sin(np.pi/4)+ 0*x[0])
    Wy.interpolate(lambda x: np.cos(np.pi/4) + 0*x[1])
    W = ufl.as_vector([Wx, Wy])
    return W

def calculate_jacobian(F, u):
    # takes in variational form F and independent variable function u, computes the derivative and then returns the Jacobian matrix 
    J = ufl.derivative(F, u)
    jacobian = fem.form(J)
    A = fem.petsc.create_matrix(jacobian)
    return jacobian, A 

def calculate_residual(F, u):
    # takes in variational form F and independent variable function u, computes the resuidual and then returns the matrix form
    residual = fem.form(F)
    L = fem.petsc.create_vector(residual)
    return residual, L

class TimeObject:
    def __init__(self, t, domain):
        self.val = t
        self.domain = domain
        self.fem_const = fem.Constant(self.domain, PETSc.ScalarType(self.val))

    def update(self, dt):
        self.val += dt
        self.fem_const = fem.Constant(self.domain, PETSc.ScalarType(self.val))



