module Config
    include("../Utils/interfaces.jl")
    
    using JSON, Parameters
    using .Interfaces
    export Cnfg

    # Yes, this is the config of the config
    struct Cnfg
        paths_dict_fnn::Dict{String, Any} 
        paths_dict_woh::Dict{String, Any} 
        paths_dict_lstm::Dict{String, Any} 
        parameters_marge::Dict{String, Any} 
        parameters_ude::Dict{String, Any} 
    end
 
    function get_path_dicts(cnfg::Cnfg)
        return cnfg.paths_dict_fnn, cnfg.paths_dict_lstm, cnfg.paths_dict_woh
    end

    function get_model_params_paths_fnn(cnfg::Cnfg, analyse_with_bfgs)    
        path_adam_load = cnfg.paths_dict_fnn["path_adam_load"]
        path_adam_save = cnfg.paths_dict_fnn["path_adam_save"]
        path_bfgs_load = cnfg.paths_dict_fnn["path_bfgs_load"]
        path_bfgs_save = cnfg.paths_dict_fnn["path_bfgs_save"]
        path_analysis_parameters = cnfg.paths_dict_fnn["path_analysis_parameters"]
        
        if analyse_with_bfgs
            path_analysis_parameters = path_bfgs_save
        else
            path_analysis_parameters = path_adam_save
        end

        return Interfaces.ModelParameters(path_adam_load, path_adam_save, path_bfgs_load, path_bfgs_save, path_analysis_parameters)
    end
    
    function get_model_params_paths_lstm(cnfg::Cnfg, analyse_with_bfgs)
        path_adam_load = cnfg.paths_dict_lstm["path_adam_load"]
        path_adam_save = cnfg.paths_dict_lstm["path_adam_save"]
        path_bfgs_load = cnfg.paths_dict_lstm["path_bfgs_load"]
        path_bfgs_save = cnfg.paths_dict_lstm["path_bfgs_save"]
        if analyse_with_bfgs
            path_analysis_parameters = path_bfgs_save
        else
            path_analysis_parameters = path_adam_save
        end
        return Interfaces.ModelParameters(path_adam_load, path_adam_save, path_bfgs_load, path_bfgs_save, path_analysis_parameters)
    end

    function get_marge_params(cnfg::Cnfg) :: Interfaces.MaRGEParams
        rho_p = cnfg.parameters_marge["particleDensity"]
        rho_f = cnfg.parameters_marge["fluidDensity"]
        rad_p = cnfg.parameters_marge["particleRadius"]
        ny = cnfg.parameters_marge["kinematicViscosity"]
        char_time = cnfg.parameters_marge["timeScale"]
        char_vel = cnfg.parameters_marge["characteristicVelocity"]
        char_length = char_vel * char_time
        beta = rho_p / rho_f
        R = (3)/(1+2*beta)
        S = (rad_p ^ 2)/(3*char_time*ny)
        G = (char_time/char_vel)*9.8
        return Interfaces.MaRGEParams(R, S, G, char_time, char_length, char_vel)
    end

    function get_adam_params(cnfg::Cnfg, learningRateKey)
        batch_size = cnfg.parameters_ude["batchSize"] 
        lr = cnfg.parameters_ude[learningRateKey] 
        num_epochs_adam = cnfg.parameters_ude["NumberEpochsAdam"] 
        return Interfaces.AdamParams(batch_size, lr, num_epochs_adam)
    end
    
    function get_bfgs_params(cnfg::Cnfg)
        max_iters_bfgs = cnfg.parameters_ude["MaxIterationsBFGS"] 
        return Interfaces.BFGSParams(max_iters_bfgs)
    end

    function get_neural_network_params(network, initial_network_params, initial_state)
        Interfaces.NeuralNetworkParams(network, initial_network_params, initial_state)
    end
    
    function get_control_flow_parameters(cnfg::Cnfg) :: Interfaces.ControlFlowParameters
        train_network_flag = cnfg.parameters_ude["trainNetwork"] == 1
        train_with_adam = cnfg.parameters_ude["trainWithAdam"] == 1
        train_with_bfgs = cnfg.parameters_ude["trainWithBFGS"] == 1
        pred_train_data = cnfg.parameters_ude["mrUde"]["createPredTrainData"] == 1
        pred_auto_test_data = cnfg.parameters_ude["mrUde"]["createPredAutomatedTestData"] == 1
        pred_auto_test_data_extra = cnfg.parameters_ude["mrUde"]["createPredAutomatedTestDataExtrapolation"] == 1
        pred_man_test_data = cnfg.parameters_ude["mrUde"]["createPredManualTestData"] == 1
        basset_distribution = cnfg.parameters_ude["mrUde"]["generateBassetDistribution"] == 1
        load_last_parameters = cnfg.parameters_ude["loadLastParameters"] == 1
        create_pred_woh = cnfg.parameters_ude["mrUde"]["createDataWoh"] == 1
        pred_ftle = cnfg.parameters_ude["mrUde"]["generateFTLEData"] == 1
        
        return Interfaces.ControlFlowParameters(train_network_flag, train_with_adam, train_with_bfgs, pred_train_data, pred_auto_test_data, pred_auto_test_data_extra, pred_man_test_data, basset_distribution, load_last_parameters, create_pred_woh, pred_ftle)
    end
    
    function get_trajectory_data(trajectories, initial_conditions, timesteps)
        return Interfaces.TrajectoryDataWithTime(trajectories, initial_conditions, timesteps)
    
    end

    function get_parameter_dict_for_saving(cnfg::Cnfg)
        @unpack R, S, G, char_time, char_length, char_vel = get_marge_params(cnfg)
        return Dict(
            "Experiment Id" => cnfg.parameters_marge["experimentId"],
            "Short description" => cnfg.parameters_marge["shortDescription"],
            "Neural Network Architecture" => cnfg.parameters_ude["modelTypes"],
            "Particle density"=> string(cnfg.parameters_marge["particleDensity"]), 
            "Fluid density"=> string(cnfg.parameters_marge["fluidDensity"]), 
            "Particle Radius"=> string(cnfg.parameters_marge["particleRadius"]), 
            "Kinematic Viscosity" => string(cnfg.parameters_marge["kinematicViscosity"]),
            "Time Scale"=> string(cnfg.parameters_marge["timeScale"]), 
            "Reynolds Number"=> string(R), 
            "Pseudo Stokes Number"=> string(S),
            "Gravity Constant" => string(G), 
            "Characteristic time" => string(char_time), 
            "Characteristic length" => string(char_length), 
            "Characteristic velocity" => string(char_vel), 
            "Initial Time"=> string(cnfg.parameters_marge["initialTime"]), 
            "Final Time"=> string(cnfg.parameters_marge["finalTime"]),
            "Final Time Extrapolation"=> string(cnfg.parameters_marge["finalTimeExtrapolation"]),
            "Stepwidth" => string(cnfg.parameters_marge["stepwidth"]),
            "Using zero inital velocity" => string(cnfg.parameters_marge["usingZeroInitialVel"])
        )
    
    end
end