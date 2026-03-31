# UDEsForMaRGE

Training Universal Differential Equations for particle trajectory prediction using Maxey–Riley dynamics.

This repository is part of a larger workflow:

1. `NumericalMethodsForMaRGE` → generate trajectory data  
2. `UDEsForMaRGE` → train neural models  
3. `UDEsAnalysis` → evaluate results  

## Quickstart

```bash
# 1. Generate or download data (see <Repo1>)
# 2. Place data into the Data/ directory
# 3. Install dependencies
julia package_manager.jl
# 4. Run training (example)
julia src/Solver/main_exp01.jl <experiment_name> true false
```
This command trains a UDE on the 3D vortex field and stores the resulting trajectories and model parameters in the corresponding experiment directory.

This repository trains a Universal Differential Equation (UDE) to approximate the Basset history term in the Maxey–Riley equations, enabling the computation of spherical particle trajectories.

To this end, two fluid fields are provided:

- a synthetic 3D vortex field
- a field based on interpolated measurement data

The results obtained with this code are documented in the paper (preprint)
"Approximation of the Basset force in the Maxey-Riley-Gatignol equations via universal differential equations" (2026).
The paper also links two additional repositories as well as the datasets used.
These repositories serve the following purposes:

- `NumericalMethodsForMaRGE`: generation of training and testing data
- `UDEsAnalysis`: analysis of the results generated with this repository

## Data Structure

To run the code from the paper, both training and test data are required.
The provided code assumes a specific directory structure, which should either be followed exactly or adapted accordingly in the code.
All data should be placed inside a folder named Data/ with the following structure:
```bash
Data/  
├── <experiment_name>/  
│ ├── Datastorage/  
│ │ ├── ExperimentParameters/  
│ │ │ ├── MaRGEParams.json  
│ │ │ └── UDEParams.json   
│ │ ├── Reference/  
│ │ │ ├── Training/  
│ │ │ │ ├── trajectories.hdf5  
│ │ │ │ └── timesteps.hdf5  
│ │ │ ├── Validation/  
│ │ │ │ ├── trajectories.hdf5  
│ │ │ │ └── timesteps.hdf5   
│ │ │ ├── AutomatedTesting/  
│ │ │ │ ├── TSpan1/  
│ │ │ │ │ ├── timesteps_basset.hdf5  
│ │ │ │ │ ├── timesteps.hdf5  
│ │ │ │ │ ├── trajectories_basset.hdf5  
│ │ │ │ │ └── trajectories.hdf5  
│ │ │ │ ├── TSpan2/  
│ │ │ │ │ ├── timesteps_basset.hdf5  
│ │ │ │ │ ├── timesteps.hdf5  
│ │ │ │ │ ├── trajectories_basset.hdf5  
│ │ │ │ │ └── trajectories.hdf5  
│ │ │ └── ManualTesting/  
│ │ ├── FNN/  
│ │ │ ├── ModelParameters/  
│ │ │ ├── Training/  
│ │ │ ├── Validation/  
│ │ │ ├── AutomatedTesting/  
│ │ │ │ ├── TSpan1/  
│ │ │ │ ├── TSpan2/  
│ │ │ │ │ ├── solution.hdf5  
│ │ │ │ │ └── timesteps.hdf5  
│ │ │ └── ManualTesting/  
│ │ ├── LSTM/  
│ │ │ ├── ModelParameters/  
│ │ │ ├── Training/  
│ │ │ ├── Validation/  
│ │ │ ├── AutomatedTesting/  
│ │ │ │ ├── TSpan1/  
│ │ │ │ ├── TSpan2/  
│ │ │ └── ManualTesting/  
│ │ ├── WOH/  
│ │ │ ├── Training/  
│ │ │ ├── Validation/  
│ │ │ ├── AutomatedTesting/  
│ │ │ │ ├── TSpan1/  
│ │ │ │ ├── TSpan2/  
│ │ │ └── ManualTesting/  
```
## Setting Up the Data
To obtain this directory structure (without creating it manually), we recommend one of the following approaches:

- Use the datasets linked in the paper and download/copy the corresponding directories
- Use `NumericalMethodsForMaRGE`, which can automatically generate the directory structure and compute the required training and testing data

## Installation

All required packages should be installed automatically when running the main scripts.
Alternatively, they can be installed manually using the provided script: `src/Solver/package_manager.jl`

## Running the Training

Once the directory structure is in place, the following scripts can be executed to start UDE training:

- `src/Solver/main_exp01.jl`
- `src/Solver/main_exp02.jl`

Training parameters and trajectory generation settings can be configured via: 

- `Data/<experiment_name>/Datastorage/ExperimentParameters/UDEParams.json`

## Model Architectures
This repository currently supports two neural network architectures:

- Feedforward Neural Network (FNN)
- Long Short-Term Memory network (LSTM)

The model implementations can be found in ```src/models/``` and can be modified or extended.

## Script: main_exp01.jl
```
src/Solver/main_exp01.jl <experiment_name> <run_FNN> <run_LSTM>
```
Applies the UDE to the vortex field.
Parameters:
- `<experiment_name>`  
  Name of the experiment (must match the folder inside `Data/`)

## Script: main_exp02.jl
Applies the trained UDE to the interpolated flow field.

The usage is equivalent to `main_exp01.jl`.

### Parameters

- `<experiment_name>`  
  Name of the experiment (must match the folder inside `Data/`)
- `<run_FNN>`  
  `true/false` — whether to train and generate data using the FNN  
- `<run_LSTM>`  
  `true/false` — whether to train and generate data using the LSTM  

---

### Notes

The interpolator is designed for fluid fields defined on an Eulerian grid.

A link to the required `.hdf5` file is provided in the paper.  
This file should be stored at: `Data/shared/Fielddata/grid.hdf5`

## Numerical Solvers
In addition to model and parameter settings, numerical solvers for the UDE can be adjusted in:
```
src/Solver/3D/ude_training.jl  
src/Solver/3D/calculate_trajectories.jl
```

Several configurations of the midpoint method were tested, but these can be replaced with other solvers if desired.


## Output

After completing training and evaluation, the directory structure will be populated with .hdf5 files.
For each trajectory set:

`timesteps.hdf5` contains the time steps at which trajectories were computed
`solution.hdf5` contains the corresponding UDE solutions

Each trajectory is stored as a separate dataset (indexed numerically).
Additionally, each .hdf5 file contains a dataset named Parameter, storing the key experiment parameters.

Other files include:

training loss values (hdf5)
trained model parameters (jld2)

## Reproducibility

To reproduce the results from the paper:

1. Generate or download the dataset using `NumericalMethodsForMaRGE`
2. Use the provided parameter files (`UDEParams.json`)
3. Run:
   julia src/Solver/main_exp01.jl <experiment_name> true true

