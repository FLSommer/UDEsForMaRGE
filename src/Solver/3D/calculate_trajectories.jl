module CalculateTrajectories3D
    using OrdinaryDiffEq, ComponentArrays, Parameters

    export calculate_trajectories

    STEPWIDTH_FACTOR = 1

    function calculate_trajectories(neural_network_params, marge_params, fluid_field, field_acc, trajectory_data)
        @unpack network, initial_network_params, initial_network_state = neural_network_params
        @unpack R, S, G, char_time, char_length, char_vel = marge_params
        
        initial_conditions = trajectory_data.initial_conditions
        timesteps = trajectory_data.timesteps

        stepwidth = timesteps[2] - timesteps[1] 
        my_dt = stepwidth * STEPWIDTH_FACTOR
        gravity_term = (1 - R) * G

        tspan = (0, stepwidth * (length(timesteps) - 1)) 
        t_0 = 0.0
        global_initial_cond = initial_conditions[1]
        global_network_state = initial_network_state
        predictions = []

        function mr_dynamics!(du, u, params, t)   
            fld =  fluid_field(marge_params, du, u, Dict([("u0" => global_initial_cond), ("R" => R)]), t)   
            x_in = Array([t; u[1]; u[2]; u[3]; u[4]; u[5]; u[6]; du[4] ; du[5]; du[6]; fld[1]; fld[2]; fld[3]; fld[4]; fld[5]; fld[6];fld[7];fld[8]; fld[9];;;]) 
            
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

        function calculate_trajectory(params, current_initial_condition, tspan = tspan)
            global_initial_cond = current_initial_condition
            global_network_state = initial_network_state
            _problem = remake(ude_prob, u0 = global_initial_cond, tspan = tspan, p = params)
            calc_traj_start_single_traj = time()
            # MARK: Set Method here 1/3
            # a)
            #sol = solve(_problem, Midpoint(), dt = my_dt, dtmin = stepwidth, force_dtmin = true, saveat = stepwidth)
            # b)
            sol = solve(_problem, Midpoint(), dt = my_dt, adaptive = false, saveat = stepwidth)
            calc_time_single_traj = time() - calc_traj_start_single_traj
            println("Duration single_traj (UDE)", calc_time_single_traj)
            return sol
        end
        
        calc_traj_start_all_traj = time()
        for current_initial_condition in initial_conditions
            pred = calculate_trajectory(initial_network_params, current_initial_condition)
            push!(predictions, pred)
        end
        calc_time_all_traj = time() - calc_traj_start_all_traj
        println("Duration all traj (UDE)", calc_time_all_traj)
        return predictions

    end


    function calculate_trajectories_woh(marge_params, fluid_field, trajectory_data)
        @unpack R, S, G, char_time, char_length, char_vel = marge_params
        
        initial_conditions, timesteps = trajectory_data.initial_conditions, trajectory_data.timesteps
        global_initial_cond = initial_conditions[1]
        predictions = []

        stepwidth = timesteps[2] - timesteps[1]
        tspan = (0, stepwidth * (length(timesteps) - 1))

        my_dt = stepwidth * STEPWIDTH_FACTOR 

        gravity_term = (1 - R) * G

        function mr_dynamics!(du, u, params, t)   
            fld =  fluid_field(marge_params, du, u, Dict([("u0" => global_initial_cond), ("R" => R)]), t)   

            du[1] = u[4] + fld[1]
            du[2] = u[5] + fld[2]
            du[3] = u[6] + fld[3]   
            
            du[4] = fld[4]  - ((1/S)*(u[4])) * R 
            du[5] = fld[5]  - ((1/S)*(u[5])) * R
            du[6] = fld[6]  - ((1/S)*(u[6])) * R - gravity_term
        end

        ude_prob = ODEProblem(mr_dynamics!, global_initial_cond, tspan)

        function calculate_trajectory(current_initial_condition, tspan = tspan)
            global_initial_cond = current_initial_condition
            _problem = remake(ude_prob, u0 = global_initial_cond, tspan = tspan)
            calc_traj_start_single_traj_woh = time()
            # MARK: Set Method here 2/3
            # a)
            #sol = solve(_problem, Midpoint(), dt = my_dt, dtmin = stepwidth, force_dtmin = true, saveat = stepwidth)
            # b)
            sol = solve(_problem, Midpoint(), dt = my_dt, adaptive = false, saveat = stepwidth)
            calc_time_single_traj_woh = time() - calc_traj_start_single_traj_woh
            println("Duration single_traj (WOH)", calc_time_single_traj_woh)
            return sol 
           
        end
        
        calc_traj_start_all_traj_woh = time()
        for current_initial_condition in initial_conditions
            pred = calculate_trajectory(current_initial_condition)
            push!(predictions, pred)
        end
        calc_time_all_traj_woh = time() - calc_traj_start_all_traj_woh
        println("Duration all traj (WOH)", calc_time_all_traj_woh)
        
        return predictions

    end
    
    function calculate_trajectories_woh_euler(marge_params, fluid_field, trajectory_data)
        @unpack R, S, G, char_time, char_length, char_vel = marge_params
        
        initial_conditions, timesteps = trajectory_data.initial_conditions, trajectory_data.timesteps
        global_initial_cond = initial_conditions[1]
        predictions = []

        stepwidth = timesteps[2] - timesteps[1]
        tspan = (0, stepwidth * (length(timesteps) - 1))

        my_dt = stepwidth * STEPWIDTH_FACTOR 

        gravity_term = (1 - R) * G

        function mr_dynamics!(du, u, params, t)   
            fld =  fluid_field(marge_params, du, u, Dict([("u0" => global_initial_cond), ("R" => R)]), t)   

            du[1] = u[4] + fld[1]
            du[2] = u[5] + fld[2]
            du[3] = u[6] + fld[3]   
            
            du[4] = fld[4]  - ((1/S)*(u[4])) * R
            du[5] = fld[5]  - ((1/S)*(u[5])) * R
            du[6] = fld[6]  - ((1/S)*(u[6])) * R - gravity_term 
        end

        ude_prob = ODEProblem(mr_dynamics!, global_initial_cond, tspan)

        function calculate_trajectory(current_initial_condition, tspan = tspan)
            global_initial_cond = current_initial_condition
            _problem = remake(ude_prob, u0 = global_initial_cond, tspan = tspan)
            solve(_problem, Euler(), dt = stepwidth, saveat = stepwidth) 
        end

        for current_initial_condition in initial_conditions
            pred = calculate_trajectory(current_initial_condition)
            push!(predictions, pred)
        end
        
        return predictions

    end

    function calculate_trajectories_with_basset_return(neural_network_params, marge_params, fluid_field, field_acc, trajectory_data)
        @unpack network, initial_network_params, initial_network_state = neural_network_params
        @unpack R, S, G, char_time, char_length, char_vel = marge_params

        initial_conditions = trajectory_data.initial_conditions
        timesteps = trajectory_data.timesteps

        stepwidth = timesteps[2] - timesteps[1] 
        my_dt = stepwidth * STEPWIDTH_FACTOR
        
        gravity_term = (1 - R) * G

        tspan = (0, stepwidth * (length(timesteps) - 1)) # This is necessary. Otherwise tspan would not be nondim
        t_0 = 0.0
        global_initial_cond = initial_conditions[1]
        global_network_state = initial_network_state
        predictions = []
        basset_term = [] # List for one basset term
        basset_terms = [] # List of lists -> Basset Terms of all trajectories
        all_basset_timesteps = [] # List of list. Timesteps for each trajectory
        basset_timesteps = []
        

        # Wee need to only save necessary timesteps and not the solver's in between steps
        stepwidth_eps = my_dt / 10
        next_save_step = 0.0
        

        function mr_dynamics!(du, u, params, t) 
            fld = fluid_field(marge_params, du, u, Dict([("u0" => global_initial_cond), ("R" => R)]), t)   
            x_in = Array([t; u[1]; u[2]; u[3]; u[4]; u[5]; u[6]; du[4]; du[5]; du[6]; fld[1]; fld[2]; fld[3]; fld[4]; fld[5]; fld[6];fld[7];fld[8]; fld[9];;;]) 
            
            prediction, updated_state = network(x_in, params, global_network_state)

            if (abs(t - next_save_step) < stepwidth_eps) || (t > next_save_step)
                push!(basset_term, [-prediction[1], -prediction[2], -prediction[3]])
                next_save_step += my_dt
                push!(basset_timesteps, t)
            end

            global_network_state = updated_state

            du[1] = u[4] + fld[1]
            du[2] = u[5] + fld[2]
            du[3] = u[6] + fld[3]   

            du[4] = fld[4]  - ((1/S)*(u[4])-(sqrt(3/(pi*S)))*prediction[1]) * R
            du[5] = fld[5]  - ((1/S)*(u[5])-(sqrt(3/(pi*S)))*prediction[2]) * R 
            du[6] = fld[6]  - ((1/S)*(u[6])-(sqrt(3/(pi*S)))*prediction[3]) * R - gravity_term
        end

        ude_prob = ODEProblem(mr_dynamics!, global_initial_cond, tspan, initial_network_params)

        function calculate_trajectory(params, current_initial_condition, tspan = tspan)
            next_save_step = 0.0
            basset_term = []
            basset_timesteps = []
            global_initial_cond = current_initial_condition
            global_network_state = initial_network_state
            _problem = remake(ude_prob, u0 = global_initial_cond, tspan = tspan, p = params)
            # MARK: Set Method here 3/3
            # We recommend choosing b) here, since adaptive stepwidth could skip certain timesteps, which may cause errors in preprocessing
            # a)
            #sol = solve(_problem, Midpoint(), dt = my_dt, dtmin = stepwidth, force_dtmin = true, saveat = stepwidth)
            # b)
            sol = solve(_problem, Midpoint(), dt = my_dt, adaptive = false, saveat = stepwidth)
            push!(basset_terms, basset_term)
            push!(all_basset_timesteps, basset_timesteps)
            return sol
        end

        for current_initial_condition in initial_conditions
            pred = calculate_trajectory(initial_network_params, current_initial_condition)
            push!(predictions, pred)
        end
        
        return predictions, basset_terms, all_basset_timesteps

    end

    function scope_test()
        some_global_var = 1
        function print_global_var()
            println("Here is your global var: ", some_global_var)
        end
        function change_global_var(val)
            some_global_var = val
        end

        print_global_var()
        change_global_var(2)
        print_global_var()

    end

end

