# A New Wildfire Risk Management Strategy Integrating Numerical PDE Modelling and Optimal Water Supression
## Krish Patel

This repository includes:
* Source code of honors thesis: *A New Wildfire Risk Management Strategy Integrating Numerical PDE Modelling and Optimal Water Supression*. 
* Template for optimization experiments performed.
* Code adapted from : https://github.com/dsanmartin/ngen-kutral

## Prerequisites

To use our framework you must install

```
Python >= 3.6.5
Numpy >= 1.13.3
Scipy >= 1.1.0
Matplotlib >= 2.2.2
```

## Usage
* The `\wildfire` directory contains the original source code for the finite difference (FD) based solution of the wildfire PDEs, from the Ngen-Kutral thesis paper.
* The `\src` directory contains classes and functions that implement the FD code to simulate the wildfire in different circumstances and provide some optimization capabilties.
* The `wildFireModel` class stores initial information about the wildfire and simulation parameters, need not be initialized.
* The `experimentalParams` class provides initial fuel and asset value maps, as well as varying initial conditions for wind and central position.
* The `probabilisticMap` class has functionality to simulate the wildfire for multiple trials, either from the initial conditions or the "fuel" and "temperature" fields obtained from previous simulations. Also has functionality to compute risk index from fuel maps.
* The `optimizer.py` file has functionality to compute the priority index ($\phi(\mathbf{x})$) for water drop using the risk map at a given time step. Exact details of computation outlined in the thesis.
* The `agent` class must be initialized with all the required fire and simulation parameters. Contains functionality to make simulation steps, or optimize for water drop location and simulate effect of water drop on fire and fuel fields.
* The `timeOptimizer` class is the top-level class for Bayesian optimization of the time at which water drops must be made. Contains functionality to compute the optimal time points for sprays given constraints, as well as simulating the fire and water drops.
* `wind.py` and `utils.py` contain helper functions and some specific functions used for experiments.

### Examples 
* See `experimentsDriver.py` for usage of the `timeOptimizer` class to determine optimal spray times and simulate, and save the resultant fire and temperature fields and metrics produced.




