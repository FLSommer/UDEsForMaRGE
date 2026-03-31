module UDETraining3D
    using OrdinaryDiffEq, Optimization, ComponentArrays, OptimizationOptimisers, Zygote, SciMLSensitivity; 
    using Statistics, Parameters, OptimizationOptimJL

    export train_network_adam, ODEParams, NeuralNetworkParams, train_network_bfgs

    # Stores information about the training process. That is shared by multiple functions
    mutable struct LocalCallbackParams
        epoch_for_callback :: Int
        batch_iteration :: Int
        losses_adam ::Array{Float64}
        avg_epoch_losses_adam ::Array{Float64}
        test_losses_adam ::Array{Float64}
    end

    STEPWIDTH_FACTOR = 1
    # MARK: Adam
    function train_network_adam(neural_network_params, marge_params, adam_params, fluid_field, field_acc, data_loader, number_training_samples, timesteps_training, test_data)
        @unpack R, S, G, char_time, char_length, char_vel = marge_params
        @unpack network, initial_network_params, initial_network_state = neural_network_params
        @unpack batch_size, lr, num_epochs_adam = adam_params
        test_trajectories, test_initial_conditions = test_data.trajectories, test_data.initial_conditions

        stepwidth = timesteps_training[2] - timesteps_training[1] 
        tspan = (0, stepwidth * (length(timesteps_training) - 1))
        gravity_term = (1 - R) * G

        my_dt = stepwidth * STEPWIDTH_FACTOR
    
        callback_params = LocalCallbackParams(1, 1, [], [], [])
        global_network_state = initial_network_state
        global_initial_cond = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


        function mr_dynamics!(du, u, params, t) 
            fld =  fluid_field(marge_params, du, u, Dict([("u0" => global_initial_cond), ("R" => R)]), t)   
            x_in = Array([t; u[1]; u[2]; u[3]; u[4]; u[5]; u[6]; du[4]; du[5]; du[6]; fld[1]; fld[2]; fld[3]; fld[4]; fld[5]; fld[6];fld[7];fld[8]; fld[9];;;]) 
            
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

        function loss_mb_wrapper(params, data)
            batch, initial_conditions = data
            loss = 0.0
            current_batch_size = length(initial_conditions)
            for i in 1 : current_batch_size
                loss += loss_mb(params, (initial_conditions[i], batch[i]))
            end
            return (loss / current_batch_size)
        end
        
        function loss_mb(params, (init_cond, true_trajectory))
            global_initial_cond = init_cond
            global_network_state = initial_network_state
            _problem = remake(ude_prob, u0 = global_initial_cond, tspan = tspan, p = params)
            # MARK: Set Method here 1/4
            # a)
            #sol = solve(_problem, Midpoint(), dt = my_dt, dtmin = stepwidth, force_dtmin = true, saveat = stepwidth,  sensealg = ReverseDiffAdjoint())
            # b)
            sol = solve(_problem, Midpoint(), dt = my_dt, adaptive = false, saveat = stepwidth, sensealg = ReverseDiffAdjoint())
            number_of_nodes = size(sol)[2]
            return (sum(abs2, sol .- true_trajectory)/number_of_nodes)
        end

        function calculate_test_loss(params)
            loss = 0.0
            length_test_data = length(test_initial_conditions)
            for i in 1 : length_test_data
                global_initial_cond = test_initial_conditions[i]
                global_network_state = initial_network_state
                _problem = remake(ude_prob, u0 = global_initial_cond, tspan = tspan, p = params)
                # MARK: Set Method here 2/4
                # a)
                #sol = solve(_problem, Midpoint(), dt = my_dt, dtmin = stepwidth, force_dtmin = true, saveat = stepwidth)
                # b)
                sol = solve(_problem, Midpoint(), dt = my_dt, adaptive = false, saveat = stepwidth)
                number_of_nodes = size(sol)[2]
                loss += (sum(abs2, sol .- test_trajectories[i])/number_of_nodes)
            end
            return (loss / length_test_data)
        end
        
        loss_callback = function (st, l)
            iterations_per_batch = ceil(Int, number_training_samples/batch_size)
            push!(callback_params.losses_adam, l)
            if mod(callback_params.batch_iteration,  iterations_per_batch) == 0 
                avg_loss = mean(callback_params.losses_adam)
                push!(callback_params.avg_epoch_losses_adam, avg_loss)
                print("Loss after epoch $(callback_params.epoch_for_callback)/$(num_epochs_adam): $(avg_loss)")
                test_loss = calculate_test_loss(st.u)

                push!(callback_params.test_losses_adam, test_loss)
                println("Testing loss: ", test_loss)

                callback_params.epoch_for_callback += 1
                callback_params.batch_iteration = 0
                callback_params.losses_adam = []
            end
            callback_params.batch_iteration += 1
            return false
        end
        
        optfunc_mb = OptimizationFunction(loss_mb_wrapper, Optimization.AutoZygote())    
        optprob_mb = OptimizationProblem(optfunc_mb, initial_network_params, data_loader)
        training_start_adam = time()
        sol = Optimization.solve(optprob_mb, Optimisers.Adam(lr); callback = loss_callback,  epochs = num_epochs_adam)
        training_time_adam = time() - training_start_adam
        println("Training Time with the Adam optimizer: ", training_time_adam)
        trained_parameters = sol.minimizer
        return callback_params.avg_epoch_losses_adam, callback_params.test_losses_adam, trained_parameters
    end

    function train_network_bfgs(neural_network_params, marge_params, bfgs_params, fluid_field, field_acc, train_data_bfgs, timesteps_training, test_data)
        @unpack network, initial_network_params, initial_network_state = neural_network_params
        @unpack R, S, G, char_time, char_length, char_vel = marge_params
        @unpack max_iters_bfgs = bfgs_params
        dirk_trajectories_bfgs, initial_conditions_bfgs = train_data_bfgs.trajectories, train_data_bfgs.initial_conditions
        test_trajectories, test_initial_conditions = test_data.trajectories, test_data.initial_conditions

        stepwidth = timesteps_training[2] - timesteps_training[1]
        my_dt = stepwidth * STEPWIDTH_FACTOR
        tspan = (0, stepwidth * (size(test_data.trajectories[1])[2] - 1))
        t_0 = 0.0

        epoch_for_bfgs_callback = 1
        losses_bfgs = []
        test_losses_bfgs = []
                
        global_network_state = initial_network_state
        global_initial_cond = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        gravity_term = (1 - R) * G

        function mr_dynamics!(du, u, params, t)   
            fld =  fluid_field(marge_params, du, u, Dict([("u0" => global_initial_cond), ("R" => R)]), t)   
            x_in = Array([t; u[1]; u[2]; u[3]; u[4]; u[5]; u[6]; du[4]; du[5]; du[6]; fld[1]; fld[2]; fld[3]; fld[4]; fld[5]; fld[6];fld[7];fld[8]; fld[9];;;]) 
            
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

        function loss_mb_wrapper_bfgs(current_parameters)
            loss = 0.0
            current_batch_size = length(initial_conditions_bfgs)
            for i in 1 : current_batch_size
                loss += loss_mb(current_parameters, (initial_conditions_bfgs[i], dirk_trajectories_bfgs[i]))
            end
            avg_loss = loss / current_batch_size
            return avg_loss
        end
                
        function loss_mb(params, (init_cond, true_trajectory))
            global_initial_cond = init_cond
            global_network_state = initial_network_state
            _problem = remake(ude_prob, u0 = global_initial_cond, tspan = tspan, p = params)
            # MARK: Set Method here 3/4
            # a)
            #sol = solve(_problem, Midpoint(), dt = my_dt, dtmin = stepwidth, force_dtmin = true, saveat = stepwidth,  sensealg = ReverseDiffAdjoint())
            # b)
            sol = solve(_problem, Midpoint(), dt = my_dt, adaptive = false, saveat = stepwidth, sensealg = ReverseDiffAdjoint())
            number_of_nodes = size(sol)[2]
            return (sum(abs2, sol .- true_trajectory)/number_of_nodes)
        end

        function calculate_test_loss(params)
            loss = 0.0
            length_test_data = length(test_initial_conditions)
            for i in 1 : length_test_data
                global_initial_cond = test_initial_conditions[i]
                global_network_state = initial_network_state
                _problem = remake(ude_prob, u0 = global_initial_cond, tspan = tspan, p = params)
                # MARK: Set Method here 4/4
                # a)
                #sol = solve(_problem, Midpoint(), dt = my_dt, dtmin = stepwidth, force_dtmin = true, saveat = stepwidth)
                # b)
                sol = solve(_problem, Midpoint(), dt = my_dt, adaptive = false, saveat = stepwidth)
                number_of_nodes = size(sol)[2]
                loss += (sum(abs2, sol .- test_trajectories[i])/number_of_nodes)
            end
            return (loss / length_test_data)
        end
        loss_callback_bfgs = function (st, l)
            push!(losses_bfgs, l)
            test_loss = calculate_test_loss(st.u)
            push!(test_losses_bfgs, test_loss)
            print("Loss after epoch $(epoch_for_bfgs_callback)/$(max_iters_bfgs): $(l)")
            println(" - Testing loss: ", test_loss)
            epoch_for_bfgs_callback += 1
            return false
        end
        
        #  MARK: LBFGS - Method
        println("+++ Finetuning with BFGS Opitmizer +++")
        optfunc_mb_2 = OptimizationFunction((net_params, other_params) -> loss_mb_wrapper_bfgs(net_params), Optimization.AutoZygote())
        optprob_mb_2 = OptimizationProblem(optfunc_mb_2, initial_network_params)
        training_start_bfgs = time()
        sol = Optimization.solve(optprob_mb_2, Optim.LBFGS(m=10), callback = loss_callback_bfgs,  maxiters = max_iters_bfgs)
        training_time_bfgs = time() - training_start_bfgs
        println("Training Time with the LBFGS optimizer: ", training_time_bfgs)

        trained_parameters = sol.minimizer      
        return losses_bfgs, test_losses_bfgs, trained_parameters
    end
end
