module Interfaces
    
    export ODEParamsAdam, NeuralNetworkParams, ODEParamsBFGS, ControlFlowParameters, ODEEvaluationParams, FluidFieldParams, ExperimentInformation, NeuralNetworkParams
    export ODEParamsTrajectories, ModelParameters
    
    struct NeuralNetworkParams
        network
        initial_network_params
        initial_network_state
    end

    struct MaRGEParams
        R :: Float64
        S :: Float64
        G :: Float64
        char_time :: Float64
        char_length :: Float64
        char_vel :: Float64
    end

    struct AdamParams
        batch_size :: Int 
        lr :: Float64
        num_epochs_adam :: Int
    end

    struct BFGSParams
        max_iters_bfgs :: Int 
    end

    struct ModelParameters
        path_adam_load :: String
        path_adam_save :: String
        path_bfgs_load :: String
        path_bfgs_save :: String
        path_analysis_parameters :: String
    end

    struct ControlFlowParameters
        train_network_flag :: Bool
        train_with_adam :: Bool
        train_with_bfgs :: Bool
        create_pred_train_data :: Bool
        create_pred_automated_test_data :: Bool
        create_pred_automated_test_data_extrapolation :: Bool
        create_pred_manual_test_data :: Bool
        generate_basset_distribution :: Bool
        load_last_parameters :: Bool
        create_pred_woh :: Bool
        pred_ftle :: Bool
    end

    struct TrajectoryDataWithTime
        trajectories
        initial_conditions
        timesteps
    end

end