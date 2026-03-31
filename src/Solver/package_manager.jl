import Pkg; 
cd(@__DIR__);
Pkg.activate(".");
Pkg.instantiate();

Pkg.add([
    "FiniteDiff", # Not really needed
    "ForwardDiff",
    "ProgressBars",
    "Interpolations",
    "LineSearches",
    "OrdinaryDiffEq", 
    "HDF5", 
    "JSON", 
    "Lux", 
    "Random", 
    "Optimization", 
    "ComponentArrays", 
    "OptimizationOptimisers", 
    "Zygote", 
    "SciMLSensitivity", 
    "JLD2", 
    "MLUtils", 
    "IterTools", 
    "OptimizationOptimJL", 
    "Statistics",
    "Parameters"
])

