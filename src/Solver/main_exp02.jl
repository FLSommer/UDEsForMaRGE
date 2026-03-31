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
include("data_handler.jl")
include("3D/ude_training.jl")
include("3D/calculate_trajectories.jl")
include("config3D.jl")
include("3D/paths3D.jl")
include("../3DFluidFields/interpolated_field.jl")
include("../Utils/integrate_basset.jl")

using .FNNs, .LSTMs, .InterpolatedField, .UDETraining3D, .CalculateTrajectories3D, .Config, .Paths3D
using .IntegrateBasset
# Setting Device (gpu currently not supported)
device = cpu_device()

# Setting random number generator for reproducability
Random.seed!(4291)
random_number_generator = Random.default_rng()

run_fnn = ARGS[2] == "true"
run_lstm = ARGS[3] == "true"

#MARK: Setup
gen_euler_woh_val = false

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

# 06.11: Added src. folder => for data one level up
default_root_folder = string(dirname(dirname(@__DIR__)), "/Data/exp02_template")
root_folder = !isempty(ARGS) ? string(dirname(dirname(@__DIR__)), "/Data/", ARGS[1]) : default_root_folder
cnfg = build_path_config(root_folder)

paths_dict_fnn, paths_dict_lstm, paths_dict_woh = Config.get_path_dicts(cnfg)
control_flow = Config.get_control_flow_parameters(cnfg)

network_fnn = FNNs.FNN()
random_network_params_fnn, initial_state_fnn = Lux.setup(random_number_generator, network_fnn)
network_model_params_fnn = Config.get_model_params_paths_fnn(cnfg, control_flow.train_with_bfgs == 1)

network_lstm = LSTMs.LSTM(19, 48, 3)
random_network_params_lstm, initial_state_lstm = Lux.setup(random_number_generator, network_lstm)
network_model_params_lstm = Config.get_model_params_paths_lstm(cnfg, control_flow.train_with_bfgs == 1)


function run_validation(fluid_field)
    println("+++ Calculating manual testing data for validation +++")
    marge_params = Config.get_marge_params(cnfg)
    parameter_dict_for_saving = Config.get_parameter_dict_for_saving(cnfg)
    trajectories_manual_testing, initial_conditions_manual_testing = load_data(paths_dict_woh["path_to_ref_solution_manual_testing_method_val"])
    timesteps_testing_manual_testing = get_training_timesteps_exp(paths_dict_woh["path_to_ref_timesteps_manual_testing_method_val"])
    test_data_manual_testing = Config.get_trajectory_data(trajectories_manual_testing, initial_conditions_manual_testing, timesteps_testing_manual_testing)
    predictions_woh_euler = CalculateTrajectories3D.calculate_trajectories_woh_euler(marge_params, fluid_field.fluid_field, test_data_manual_testing)
    write_sol_array_in_hdf5(predictions_woh_euler, paths_dict_woh["path_to_timesteps_manual_testing"], paths_dict_woh["path_to_solution_manual_testing"], parameter_dict_for_saving)
end



function run_exp(network, random_network_params, initial_state,  paths_dict, learning_rate_key, model_parameters, fluid_field, rng)
    marge_params = Config.get_marge_params(cnfg)
    adam_params = Config.get_adam_params(cnfg, learning_rate_key)
    bfgs_params = Config.get_bfgs_params(cnfg)
    parameter_dict_for_saving = Config.get_parameter_dict_for_saving(cnfg)

    @unpack path_adam_load, path_adam_save, path_bfgs_load, path_bfgs_save, path_analysis_parameters = model_parameters

    number_training_samples = size(get_key_list(paths_dict["path_to_training_trajectories"]))[1] - 1


    data_loader = get_dataloader(paths_dict["path_to_training_trajectories"], adam_params.batch_size, device, rng)
    trajectories, initial_conditions = load_data(paths_dict["path_to_training_trajectories"])
    timesteps_training = get_training_timesteps_exp(paths_dict["path_to_training_timesteps"])
    train_data = Config.get_trajectory_data(trajectories, initial_conditions, timesteps_training)

    # Train Data - BFGS (Option to not train on hole dataset)
    data_keys_train_bfgs = [string(i) for i in 1:number_training_samples]  
    initial_conditions_bfgs, train_trajectories_bfgs =  get_training_array(paths_dict["path_to_training_trajectories"], keys_trajectories = data_keys_train_bfgs)
    bfgs_data = Config.get_trajectory_data(train_trajectories_bfgs, initial_conditions_bfgs, timesteps_training)

    # Test Data
    trajectories, initial_conditions = load_data(paths_dict["path_to_automated_testing_trajectories"])
    timesteps_testing = get_training_timesteps_exp(paths_dict["path_to_automated_testing_ref_trajectories_time"])
    test_data = Config.get_trajectory_data(trajectories, initial_conditions, timesteps_testing)

    # Validation Data
    trajectories_validation, initial_conditions_validation = load_data(paths_dict["path_to_validation_trajectories"])
    timesteps_validation = get_training_timesteps_exp(paths_dict["path_to_validation_timesteps"])
    validation_data = Config.get_trajectory_data(trajectories_validation, initial_conditions_validation, timesteps_validation)

    if control_flow.train_network_flag && control_flow.train_with_adam
        println("+++ Training with Adam Optimizer +++")
        random_network_params = ComponentArray{Float64}(random_network_params)
        if control_flow.load_last_parameters
            println("+++ Using pretrained parameters +++")
            initial_network_params = JLD2.load(path_adam_load, "current_parameters")
        else
            println("+++ Using random parameters +++")
            initial_network_params = random_network_params
        end
        
        neural_network_params = Config.get_neural_network_params(network, initial_network_params, initial_state)
        avg_epoch_losses_adam, test_losses_adam, current_parameters  = UDETraining3D.train_network_adam(neural_network_params, marge_params, adam_params, fluid_field.fluid_field, fluid_field.get_dudt, data_loader, number_training_samples, timesteps_training, validation_data)
        
        jldsave(path_adam_save; current_parameters)
        write_losses(avg_epoch_losses_adam, paths_dict["path_to_loss_file_adam"])
        write_losses(test_losses_adam, paths_dict["path_to_test_loss_file_adam"])
    end

    if control_flow.train_network_flag && control_flow.train_with_bfgs
        println("+++ Training with BFGS Optimizer +++")
        println("+++ Loading pretrained parameters from ", path_bfgs_load)
        initial_network_params = JLD2.load(path_bfgs_load, "current_parameters")
        neural_network_params = Config.get_neural_network_params(network, initial_network_params, initial_state)
        
        losses_bfgs, test_losses_bfgs, current_parameters = UDETraining3D.train_network_bfgs(neural_network_params, marge_params, bfgs_params, fluid_field.fluid_field, fluid_field.get_dudt, bfgs_data, timesteps_training, validation_data)
        println("Saving parameters to: ", path_bfgs_save)
        jldsave(path_bfgs_save; current_parameters)
        write_losses(losses_bfgs, paths_dict["path_to_loss_file_bfgs"])
        write_losses(test_losses_bfgs, paths_dict["path_to_test_loss_file_bfgs"])
    end

    # Evaluation (sinlge trajectories)
    if control_flow.create_pred_train_data
        println("+++ Calculating Training Trajectories +++")
        println("Using the follwing parameters for generating the trajectories: ", path_analysis_parameters)
        
        random_network_params, initial_state = Lux.setup(random_number_generator, network)
        initial_network_params = JLD2.load(path_analysis_parameters, "current_parameters")
        neural_network_params = Config.get_neural_network_params(network, initial_network_params, initial_state)

        println("----------------- Calculating Trajectories UDE Train -------------------------------")
        predictions = CalculateTrajectories3D.calculate_trajectories(neural_network_params, marge_params, fluid_field.fluid_field, fluid_field.get_dudt, train_data)
        write_sol_array_in_hdf5(predictions, paths_dict["path_to_timesteps"], paths_dict["path_to_solution"], parameter_dict_for_saving)
        
        println("----------------- Calculating Trajectories WOH Train -------------------------------")
        predictions_woh = CalculateTrajectories3D.calculate_trajectories_woh(marge_params, fluid_field.fluid_field, train_data)
        write_sol_array_in_hdf5(predictions_woh, paths_dict_woh["path_to_timesteps"], paths_dict_woh["path_to_solution"], parameter_dict_for_saving)

        predictions = CalculateTrajectories3D.calculate_trajectories(neural_network_params, marge_params, fluid_field.fluid_field, fluid_field.get_dudt, validation_data)
        println("----------------- Done Calculating Validation UDE -------------------------------")
        write_sol_array_in_hdf5(predictions, paths_dict["path_to_timesteps_validation"], paths_dict["path_to_solution_validation"], parameter_dict_for_saving)
        println("----------------- Calculating Validation WOH -------------------------------")
        predictions_woh = CalculateTrajectories3D.calculate_trajectories_woh(marge_params, fluid_field.fluid_field, validation_data)
        write_sol_array_in_hdf5(predictions_woh, paths_dict_woh["path_to_timesteps_validation"], paths_dict_woh["path_to_solution_validation"], parameter_dict_for_saving)
    end

    if control_flow.create_pred_automated_test_data
        println("+++ Calculating Automated Testing Trajectories +++")
        
        network_weights = JLD2.load(path_analysis_parameters, "current_parameters")
        neural_network_params = Config.get_neural_network_params(network, network_weights, initial_state)
        
        # Calculate Prediction with neural network
        println("----------------- Calculating Trajectories UDE Test Tspan1 -------------------------------")
        predictions = CalculateTrajectories3D.calculate_trajectories(neural_network_params, marge_params, fluid_field.fluid_field, fluid_field.get_dudt, test_data)
        write_sol_array_in_hdf5(predictions, paths_dict["path_to_timesteps_automated_testing_tspan_1"], paths_dict["path_to_solution_automated_testing_tspan_1"], parameter_dict_for_saving)
        
        # Calculate prediction without history term
        println("----------------- Calculating Trajectories WOH Test Tspan1 -------------------------------")
        predictions_woh = CalculateTrajectories3D.calculate_trajectories_woh(marge_params, fluid_field.fluid_field, test_data)
        write_sol_array_in_hdf5(predictions_woh, paths_dict_woh["path_to_timesteps_automated_testing_tspan_1"], paths_dict_woh["path_to_solution_automated_testing_tspan_1"], parameter_dict_for_saving)
    end

    if control_flow.create_pred_automated_test_data_extrapolation
        println("+++ Calculating Automated Testing Trajectories on extrapolation timespan +++")
        
        trajectories_extrapolation, initial_conditions = load_data(paths_dict["path_to_automated_testing_trajectories_extrapolation"])
        timesteps_testing_extrapolation = get_training_timesteps_exp(paths_dict["path_to_automated_testing_ref_trajectories_time_extrapolation"])
        test_data_extrapolation = Config.get_trajectory_data(trajectories_extrapolation, initial_conditions, timesteps_testing_extrapolation)
        
        initial_network_params = JLD2.load(path_analysis_parameters, "current_parameters")
        neural_network_params = Config.get_neural_network_params(network, initial_network_params, initial_state)

        println("----------------- Calculating Trajectories UDE Test Tspan2 -------------------------------")
        predictions = CalculateTrajectories3D.calculate_trajectories(neural_network_params, marge_params, fluid_field.fluid_field, fluid_field.get_dudt, test_data_extrapolation)
        write_sol_array_in_hdf5(predictions, paths_dict["path_to_timesteps_automated_testing_tspan_2"], paths_dict["path_to_solution_automated_testing_tspan_2"], parameter_dict_for_saving)

        println("----------------- Calculating Trajectories WOH Test Tspan2 -------------------------------")
        predictions_woh = CalculateTrajectories3D.calculate_trajectories_woh(marge_params, fluid_field.fluid_field, test_data_extrapolation)
        write_sol_array_in_hdf5(predictions_woh, paths_dict_woh["path_to_timesteps_automated_testing_tspan_2"], paths_dict_woh["path_to_solution_automated_testing_tspan_2"], parameter_dict_for_saving)
    end
    
    # Stokes Basset Distribution
    if control_flow.generate_basset_distribution

        println("+++ Calculating Trajectories with basset distribution +++")
        network_weights = JLD2.load(path_analysis_parameters, "current_parameters")
        neural_network_params = Config.get_neural_network_params(network, network_weights, initial_state)
        
        predictions, basset_terms, all_basset_timesteps = CalculateTrajectories3D.calculate_trajectories_with_basset_return(neural_network_params, marge_params, fluid_field.fluid_field, fluid_field.get_dudt, test_data)
    
        path_basset_values = paths_dict["path_to_solution_automated_testing_tspan_1_basset_values"]
        path_basset_timesteps = paths_dict["path_to_solution_automated_testing_tspan_1_basset_values_timesteps"]
        path_basset_values_integrated = paths_dict["path_to_solution_automated_testing_tspan_1_basset_values_integrated"]
        
        write_basset_array_in_hdf5(predictions, basset_terms, path_basset_timesteps, path_basset_values, parameter_dict_for_saving)
        # Postprocessing: Numerically integrate basset values
        integrate_basset(path_basset_values, path_basset_values_integrated, path_basset_timesteps)
    end 

end

start_time = time()
fluid_field_param = InterpolatedField

if run_fnn
    Random.seed!(4698)
    random_number_generator_fnn = Random.default_rng()
    run_exp(network_fnn, random_network_params_fnn, initial_state_fnn, paths_dict_fnn, "learningRate", network_model_params_fnn, fluid_field_param, random_number_generator_fnn)
end
if run_lstm
    Random.seed!(4896)
    random_number_generator_lstm = Random.default_rng()
    println("Here are the random network params of the lstm", random_network_params_lstm[1][1][1])
    run_exp(network_lstm, random_network_params_lstm, initial_state_lstm, paths_dict_lstm, "learningRateLSTM", network_model_params_lstm, fluid_field_param, random_number_generator_lstm)
end
if gen_euler_woh_val
    run_validation(fluid_field_param)
end


println("+++Done: Programm terminated without errors in: ", time() - start_time)

