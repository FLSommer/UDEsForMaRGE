import Pkg; 
cd(@__DIR__);
Pkg.activate(".");
Pkg.instantiate();

# Julia Packages
using OrdinaryDiffEq, HDF5, JSON, Lux, Random, Optimization, ComponentArrays, OptimizationOptimisers, Zygote; 
using SciMLSensitivity, JLD2, MLUtils, IterTools, OptimizationOptimJL, Parameters

# Custom Files
include("../Models/FNNs.jl")
include("../Models/LSTMs.jl")
include("../3DFluidFields/vortex_3d_omega_tz_nondim.jl")
include("data_handler.jl")
include("3D/ude_training.jl")
include("3D/calculate_trajectories.jl")
include("config3D.jl")
include("3D/paths3D.jl")
include("../Utils/integrate_basset.jl")

using .FNNs, .LSTMs, .VortexOmegaTZNondim, .UDETraining3D, .CalculateTrajectories3D, .Config, .Paths3D
using .IntegrateBasset
# Setting Device (gpu currently not supported)
device = cpu_device()

# Setting random number generator for reproducability
Random.seed!(4291)
random_number_generator = Random.default_rng()

function build_path_config(root_folder)
    paths_dict_fnn = Paths3D.get_paths_dict_3D(root_folder, "FNN")
    paths_dict_woh = Paths3D.get_paths_dict_3D(root_folder, "WOH")
    paths_dict_lstm = Paths3D.get_paths_dict_3D(root_folder, "LSTM")

    path_to_parameters_marge = paths_dict_fnn["path_to_parameters_marge"]
    path_to_parameters_ude = paths_dict_fnn["path_to_parameters_ude"]

    parameters_marge = JSON.parsefile(path_to_parameters_marge)
    parameters_ude = JSON.parsefile(path_to_parameters_ude)

    return Config.Cnfg(paths_dict_fnn, paths_dict_woh, paths_dict_lstm, parameters_marge, parameters_ude)
end 


STEPWIDTH_FACTOR = 1
#
# Set config and shared variables 
#

default_root_folder = string(dirname(dirname(@__DIR__)), "/Data/exp02_template")
root_folder = !isempty(ARGS) ? string(dirname(dirname(@__DIR__)), "/Data/", ARGS[1]) : default_root_folder
cnfg = build_path_config(root_folder)
control_flow = Config.get_control_flow_parameters(cnfg)
marge_params = Config.get_marge_params(cnfg)
fluid_field = VortexOmegaTZNondim
paths_dict_fnn, paths_dict_lstm, paths_dict_woh = Config.get_path_dicts(cnfg)

#
# Set FNN params
#
network_fnn = FNNs.FNN()
random_network_params_fnn, initial_state_fnn = Lux.setup(random_number_generator, network_fnn)
network_model_params_fnn = Config.get_model_params_paths_fnn(cnfg, control_flow.train_with_bfgs == 1)

@unpack path_adam_load, path_adam_save, path_bfgs_load, path_bfgs_save, path_analysis_parameters = network_model_params_fnn

network_weights_fnn = JLD2.load(path_analysis_parameters, "current_parameters")
neural_network_params_fnn = Config.get_neural_network_params(network_fnn, network_weights_fnn, initial_state_fnn)


trajectories_fnn, initial_conditions_fnn = load_data(paths_dict_fnn["path_to_automated_testing_trajectories"])
timesteps_testing_fnn = get_training_timesteps_exp(paths_dict_fnn["path_to_automated_testing_ref_trajectories_time"])
test_data_fnn = Config.get_trajectory_data(trajectories_fnn, initial_conditions_fnn, timesteps_testing_fnn)

#
# Set LSTM params
#
network_lstm = LSTMs.LSTM(19, 48, 3)
random_network_params_lstm, initial_state_lstm = Lux.setup(random_number_generator, network_lstm)
network_model_params_lstm = Config.get_model_params_paths_lstm(cnfg, control_flow.train_with_bfgs == 1)
@unpack path_adam_load, path_adam_save, path_bfgs_load, path_bfgs_save, path_analysis_parameters = network_model_params_lstm
network_weights_lstm = JLD2.load(path_analysis_parameters, "current_parameters")
neural_network_params_lstm = Config.get_neural_network_params(network_lstm, network_weights_lstm, initial_state_lstm)

trajectories_lstm, initial_conditions_lstm = load_data(paths_dict_lstm["path_to_automated_testing_trajectories"])
timesteps_testing_lstm = get_training_timesteps_exp(paths_dict_lstm["path_to_automated_testing_ref_trajectories_time"])
test_data_lstm = Config.get_trajectory_data(trajectories_lstm, initial_conditions_lstm, timesteps_testing_lstm)



using Statistics

function measure_ude_ressources(
    neural_network_params,
    marge_params,
    fluid_field,
    trajectory_data;
    num_runs::Int = 100,
)
    @unpack network, initial_network_params, initial_network_state = neural_network_params
    @unpack R, S, G, char_time, char_length, char_vel = marge_params

    timesteps = trajectory_data.timesteps

    stepwidth = timesteps[2] - timesteps[1]
    my_dt = stepwidth * STEPWIDTH_FACTOR
    gravity_term = (1 - R) * G

    tspan = (0.0, stepwidth * (length(timesteps) - 1))

    global_initial_cond = [
        -1.0,
        -0.5,
        1.0,
        0.0,
        0.0,
        0.0,
    ]

    # Captured recurrent state.
    global_network_state = deepcopy(initial_network_state)

    function mr_dynamics!(du, u, params, t)
        fld = fluid_field(
            marge_params,
            du,
            u,
            Dict(
                "u0" => global_initial_cond,
                "R" => R,
            ),
            t,
        )

        acc_1 = fld[4] - (R / S) * u[4]
        acc_2 = fld[5] - (R / S) * u[5]
        acc_3 = fld[6] - (R / S) * u[6] - gravity_term

        x_in = Array([
            t;
            u[1];
            u[2];
            u[3];
            u[4];
            u[5];
            u[6];
            du[4];
            acc_1;
            acc_2;
            acc_3;
            fld[2];
            fld[3];
            fld[4];
            fld[5];
            fld[6];
            fld[7];
            fld[8];
            fld[9];;;
        ])

        prediction, updated_state =
            network(
                x_in,
                params,
                global_network_state,
            )

        global_network_state = updated_state

        du[1] = u[4] + fld[1]
        du[2] = u[5] + fld[2]
        du[3] = u[6] + fld[3]

        du[4] =
            fld[4] -
            (
                (1 / S) * u[4] -
                sqrt(3 / (π * S)) * prediction[1]
            ) * R

        du[5] =
            fld[5] -
            (
                (1 / S) * u[5] -
                sqrt(3 / (π * S)) * prediction[2]
            ) * R

        du[6] =
            fld[6] -
            (
                (1 / S) * u[6] -
                sqrt(3 / (π * S)) * prediction[3]
            ) * R -
            gravity_term
    end

    ude_prob = ODEProblem(
        mr_dynamics!,
        global_initial_cond,
        tspan,
        initial_network_params,
    )

    # ---------------------------------------------------------
    # Warm-up
    # ---------------------------------------------------------

    global_network_state = deepcopy(initial_network_state)

    warmup_problem = remake(
        ude_prob;
        u0 = copy(global_initial_cond),
        tspan = tspan,
        p = initial_network_params,
    )

    solve(
        warmup_problem,
        AB3();
        dt = my_dt,
        adaptive = false,
        saveat = stepwidth,
    )

    # ---------------------------------------------------------
    # Benchmark
    # ---------------------------------------------------------

    times = Vector{Float64}(undef, num_runs)
    allocated_bytes = Vector{Int}(undef, num_runs)
    gc_times = Vector{Float64}(undef, num_runs)

    for i in 1:num_runs
        # Important for LSTM:
        # every solve starts with exactly the same recurrent state.
        global_network_state = deepcopy(initial_network_state)

        # Fresh ODEProblem, but NOT part of measured solve time.
        problem = remake(
            ude_prob;
            u0 = copy(global_initial_cond),
            tspan = tspan,
            p = initial_network_params,
        )

        GC.gc()

        result = @timed solve(
            problem,
            AB3();
            dt = my_dt,
            adaptive = false,
            saveat = stepwidth,
        )

        times[i] = result.time
        allocated_bytes[i] = result.bytes
        gc_times[i] = result.gctime

        println(
            "Run $(i)/$(num_runs): ",
            "time = $(round(times[i], digits=4)) s, ",
            "allocated = $(round(allocated_bytes[i] / 1024^2, digits=2)) MiB, ",
            "GC time = $(round(gc_times[i], digits=4)) s",
        )
    end

    stats = (
        num_runs = num_runs,

        mean_time = mean(times),
        std_time = std(times),
        min_time = minimum(times),
        max_time = maximum(times),

        mean_allocated_bytes = mean(allocated_bytes),
        std_allocated_bytes = std(allocated_bytes),

        mean_gc_time = mean(gc_times),

        times = times,
        allocated_bytes = allocated_bytes,
        gc_times = gc_times,
    )

    println()
    println("==================================================")
    println("UDE AB3 benchmark")
    println("==================================================")
    println("Runs:             ", stats.num_runs)

    println(
        "Mean time:        ",
        round(stats.mean_time, digits=6),
        " s",
    )

    println(
        "Std. time:        ",
        round(stats.std_time, digits=6),
        " s",
    )

    println(
        "Min / max time:   ",
        round(stats.min_time, digits=6),
        " / ",
        round(stats.max_time, digits=6),
        " s",
    )

    println(
        "Mean allocation:  ",
        round(
            stats.mean_allocated_bytes / 1024^2,
            digits=3,
        ),
        " MiB",
    )

    println(
        "Std. allocation:  ",
        round(
            stats.std_allocated_bytes / 1024^2,
            digits=3,
        ),
        " MiB",
    )

    println(
        "Mean GC time:     ",
        round(stats.mean_gc_time, digits=6),
        " s",
    )

    println("==================================================")

    return stats
end


#
# Trajectory Data
#

function old_measure_ude_ressources(neural_network_params, marge_params, fluid_field, trajectory_data)
    @unpack network, initial_network_params, initial_network_state = neural_network_params
    @unpack R, S, G, char_time, char_length, char_vel = marge_params
    
    initial_conditions = trajectory_data.initial_conditions
    timesteps = trajectory_data.timesteps

    stepwidth = timesteps[2] - timesteps[1] 
    my_dt = stepwidth * STEPWIDTH_FACTOR
    gravity_term = (1 - R) * G

    tspan = (0, stepwidth * (length(timesteps) - 1)) 
    t_0 = 0.0
    global_initial_cond = [-1.0, -0.5, 1.0, 0.0, 0.0, 0.0]

    global_network_state = initial_network_state
    predictions = []

    function mr_dynamics!(du, u, params, t)   
        fld =  fluid_field(marge_params, du, u, Dict([("u0" => global_initial_cond), ("R" => R)]), t)   
        
        acc_1 = fld[4]  - (1/S)*(u[4]) * R
        acc_2 = fld[5]  - (1/S)*(u[5]) * R 
        acc_3 = fld[6]  - (1/S)*(u[6]) * R - gravity_term

        x_in = Array([t; u[1]; u[2]; u[3]; u[4]; u[5]; u[6]; du[4] ; acc_1; acc_2; acc_3; fld[2]; fld[3]; fld[4]; fld[5]; fld[6];fld[7];fld[8]; fld[9];;;]) 
        
        prediction, updated_state = network(x_in, params, global_network_state)
        global_network_state = updated_state

        du[1] = u[4] + fld[1]
        du[2] = u[5] + fld[2]
        du[3] = u[6] + fld[3]   

        du[4] = fld[4]  - ((1/S)*(u[4])-(sqrt(3/(pi*S)))*prediction[1]) * R
        du[5] = fld[5]  - ((1/S)*(u[5])-(sqrt(3/(pi*S)))*prediction[2]) * R 
        du[6] = fld[6]  - ((1/S)*(u[6])-(sqrt(3/(pi*S)))*prediction[3]) * R - gravity_term
    end

    
    
    ude_prob = ODEProblem(mr_dynamics!, global_initial_cond, tspan, initial_network_params)



    global_network_state = initial_network_state
    _problem = remake(ude_prob, u0 = global_initial_cond, tspan = tspan, p = params)
    solve(_problem, Midpoint(), dt = my_dt, adaptive = false, saveat = stepwidth)
    
end



# FNN 
#measure_ude_ressources(neural_network_params_fnn, marge_params, fluid_field, test_data_fnn)

# LSTM 
#measure_ude_ressources(neural_network_params_lstm, marge_params, fluid_field, test_data_lstm)


# FNN 
#measure_ude_ressources(neural_network_params_fnn, marge_params, fluid_field.fluid_field, test_data_fnn)

# LSTM 
measure_ude_ressources(neural_network_params_lstm, marge_params, fluid_field.fluid_field, test_data_lstm)




#example: julia ressource_measure.jl measure_ressources_template_ude