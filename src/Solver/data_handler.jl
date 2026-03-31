import Pkg; 
cd(@__DIR__);
Pkg.activate(".");
#Pkg.instantiate();

using HDF5; 
using MLUtils;
import Random;  
using Lux; 
using IterTools; 
#using LuxCUDA; 


# Settings for Random number generator
random_number_generator = Random.default_rng()
Random.seed!(4291)

struct TrajectoryWorker
    params::Dict{String,Any}
end


#############################################################################
#                                                                           #             
#       Marked for deletion: Only used for training on single traj.         # 
#                           Not used anymore                                #
#############################################################################

function get_training_data(path_timesteps, path_trajectories, keys_trajectories = ["1"])
    if length(keys_trajectories) != 1
        println("Warning: Loading more than one trajectory for training is currently not supported! Loading first entry")
        keys_trajectories = ["1"]
    end
    key = keys_trajectories[1]
    traj_file = h5open(path_trajectories, "r") 
    trajectories = Array(traj_file[key])
    close(traj_file)
    timestep_file = h5open(path_timesteps, "r")
    parameters = Array(timestep_file["Parameters"])
    timesteps = Array(timestep_file["default"])
    close(timestep_file)
    return timesteps, trajectories, parameters
end

function get_training_timesteps_exp(path_timesteps)
    timestep_file = h5open(path_timesteps, "r")
    timesteps = Array(timestep_file["timesteps"])
    close(timestep_file)
    return timesteps
end

function get_training_timesteps(path_training_data)
    timestep_file = h5open(path_training_data, "r")
    timesteps = Array(timestep_file["t"])
    close(timestep_file)
    return timesteps
end

#############################################################################
#                                                                           #             
#       Opens file of training traj. Returns i) Array of all trajecotries   # 
#       ii) List of initial cond. (first entries) of training traj          #
#############################################################################

function get_training_array(path_trajectories; keys_trajectories = ["1"])
    trajectories_array = []
    initial_conditions_array = []
    traj_file = h5open(path_trajectories, "r") 
    for key in keys_trajectories
        trajectory = Array(traj_file[key])
        initial_condition = Array(traj_file[key])[:,1]
        push!(trajectories_array, trajectory)
        push!(initial_conditions_array, initial_condition)  
    end  
    close(traj_file)
    return initial_conditions_array, trajectories_array
end

#############################################################################
#                                                                           #             
#                       Marked for deletion                                 # 
#                                                                           #
#############################################################################

function write_in_hdf5(sol, path_to_timesteps, path_to_solution, experiment_parameters)
    h5open(path_to_timesteps, "w") do file
        file["Parameters"] = JSON.json(experiment_parameters)
        file["default"] = sol.t
    end
    h5open(path_to_solution, "w") do file
        positions  = sol.u; 
        num_entries = size(positions)[1]
        length_entry = size(positions[1])[1]
        positions = reshape(vcat(positions...),length_entry,num_entries)
        file["Parameters"] = JSON.json(experiment_parameters)
        file["1"] = positions
    end
end



#############################################################################
#                                                                           #             
#       Generates solution and timestep file for a given solution           # 
#       Writes experiment parameters in both                                #
#############################################################################

function write_sol_array_in_hdf5(solutions, path_to_timesteps, path_to_solution, experiment_parameters)

    h5open(path_to_timesteps, "w") do file
        file["Parameters"] = JSON.json(experiment_parameters)
        file["timesteps"] = solutions[1].t
    end
    h5open(path_to_solution, "w") do file
        file["Parameters"] = JSON.json(experiment_parameters)
        # Number of particles: length of keys - 1 (<- "Parameters")
        np = length(solutions)
        x = 1     
        for particle_no in 1:np     
            positions  = solutions[particle_no].u; 
            num_entries = size(positions)[1]
            length_entry = size(positions[1])[1]
            positions = reshape(vcat(positions...),length_entry,num_entries)
            file[string(particle_no)] = positions
        end
    end
end

#############################################################################         
#       Generates basset term file including the timesteps and experiment - # 
#       - parameters                                                        #
#############################################################################

function write_basset_array_in_hdf5(solutions, basset_values, path_to_timesteps, path_to_solution, experiment_parameters)
    num_timesteps = 0
    h5open(path_to_timesteps, "w") do file
        #file["Parameters"] = JSON.json(experiment_parameters)
        solution_times = solutions[1].t
        file["timesteps"] = solution_times
        num_timesteps = size(solution_times)[1]
    end
    h5open(path_to_solution, "w") do file
        file["Parameters"] = JSON.json(experiment_parameters)
        # Number of particles: length of keys - 1 (<- "Parameters")
        np = length(basset_values)  
        for particle_no in 1:np  
            positions = solutions[particle_no].u; 
            num_entries = size(positions)[1]
            length_entry = size(positions[1])[1]
            positions = reshape(vcat(positions...),length_entry,num_entries)
            
            basset_vals = reshape(vcat(basset_values[np]...), 3, num_timesteps)
            output = vcat(positions, basset_vals)
            file[string(particle_no)] = output
        end
    end
end

function write_basset_array_in_hdf5_old(basset_values, basset_timesteps, path_to_solution, experiment_parameters)

    h5open(path_to_solution, "w") do file

        file["Parameters"] = JSON.json(experiment_parameters)

        # Number of particles: length of keys - 1 (<- "Parameters")
        np = length(basset_values)
        x = 1     
        for particle_no in 1:np     

            output_matrix = zeros(4,length(basset_values[particle_no]))
            for timestep_index in 1:length(basset_values[particle_no])
                output_matrix[1, timestep_index] = basset_values[particle_no][timestep_index][1]
                output_matrix[2, timestep_index] = basset_values[particle_no][timestep_index][2]
                output_matrix[3, timestep_index] = basset_values[particle_no][timestep_index][3]
                output_matrix[4, timestep_index] = basset_timesteps[particle_no][timestep_index]
            end
            file[string(particle_no)] = output_matrix
        end
    end
end


#############################################################################            
#       Generates solution and timestep file for a given solution           # 
#       Writes experiment parameters in both.                               #
#       Addtionaly: Array with particle names is passed.                    #                               
#############################################################################

function write_sol_array_in_hdf5_with_names(solutions, path_to_timesteps, path_to_solution, experiment_parameters, particle_names)
    h5open(path_to_timesteps, "w") do file
        file["Parameters"] = JSON.json(experiment_parameters)
        file["default"] = solutions[1].t
    end
    h5open(path_to_solution, "w") do file
        file["Parameters"] = JSON.json(experiment_parameters)
        # Number of particles: length of keys - 1 (<- "Parameters")
        np = length(solutions)   
        for particle_no in 1:np     
            positions  = solutions[particle_no].u; 
            num_entries = size(positions)[1]
            length_entry = size(positions[1])[1]
            positions = reshape(vcat(positions...),length_entry,num_entries)
            file[particle_names[particle_no]] = positions
        end
    end
end


#############################################################################
#                                                                           #            
#      Stores course of stokes drag and history term in hdf5                #
#                                                                           #                                
#############################################################################

function write_analyzing_array_in_hdf5(prediction_1_list, prediction_2_list, stokes_term_1_list, stokes_term_2_list, timestep_list, path_to_analyzing_file)
    h5open(path_to_analyzing_file, "w") do file
        np = length(prediction_1_list)  
        for particle_no in 1:np     
            # Rewrite everything into a matrix to save it as hdf5. (There are some problems with saving arrays)
            output_matrix = zeros(5,length(prediction_1_list[particle_no]))
            for timestep_index in 1:length(prediction_1_list[particle_no])
                output_matrix[1, timestep_index] = prediction_1_list[particle_no][timestep_index]
                output_matrix[2, timestep_index] = prediction_2_list[particle_no][timestep_index]
                output_matrix[3, timestep_index] = stokes_term_1_list[particle_no][timestep_index]
                output_matrix[4, timestep_index] = stokes_term_2_list[particle_no][timestep_index]
                output_matrix[5, timestep_index] = timestep_list[particle_no][timestep_index]
            end          
            file[string(particle_no)] = output_matrix
        end
    end
end



#############################################################################
#                                                                           #            
#      Returns initial value of trajectory by key.                          #
#      (=First entry of ref. solution)                                      #                    
############################################################################# 

function get_initial_training_condition_by_key(path_trajectories, key)
    traj_file = h5open(path_trajectories, "r")
    return Array(traj_file[key[1]])[:,1]
end


#
#
#
#
# Data Loader
#
#
#
#


#############################################################################           
#      Reads in alldata from given reference sol. file. No keys are passed! #
#      i) Array of all trajecotries                                         # 
#      ii) List of initial cond. (first entries) of training traj.          #                   
############################################################################# 

function load_data(path_trajectories)
    traj_file = h5open(path_trajectories, "r")
    g = HDF5.root(traj_file)
    # Number of particles: length of keys - 1 (<- "Parameters")
    np = length(keys(g)) - 1
    training_data = Matrix{Float64}[]
    intial_conditions = Vector{Float64}[]
    for particle in 1:np
        push!(training_data, Array(traj_file[string(particle)]))
        push!(intial_conditions, Array(traj_file[string(particle)])[:,1])
    end
    close(traj_file)
    return training_data, intial_conditions
end

############################################################################# 
#                                                                           #            
#      Calls load_data() and generates dataloader object                    #
#                                                                           #                    
############################################################################# 

function get_dataloader(path_trajectories, batch_size, device, rng)
    training_data, intial_conditions = load_data(path_trajectories)
    training_data = training_data #|> device; 
    intial_conditions = intial_conditions #|> device; 
    println("+++ Creating datagenerator with sample size: ", length(training_data), " +++")
    println("+++ Length of each sample", length(training_data[1]), " +++")
    return DataLoader((training_data, intial_conditions), batchsize = batch_size, rng = rng, shuffle=true)
end


#############################################################################           
#      Reads in alldata from given reference sol. file. No keys are passed! #
#      i) Array of all trajecotries                                         # 
#      ii) List of initial cond. (first entries) of training traj.          #                   
############################################################################# 

function load_data_simulation(path_trajectories)
    traj_file = h5open(path_trajectories, "r")
    g = HDF5.root(traj_file)
    # Number of particles: length of keys - 1 (<- "Parameters"). Not needed but still in. 
    np = length(keys(g)) - 1
    training_data = Matrix{Float64}[]
    intial_conditions = Vector{Float64}[]
    particle_names = []
    for key in keys(g)
        push!(training_data, Array(traj_file[key]))
        push!(intial_conditions, Array(traj_file[key])[:,1])
        push!(particle_names, key)
    end
    return training_data, intial_conditions, particle_names
end

############################################################################# 
#                                                                           #            
#      Calls load_data_simulation() and generates dataloader object         #
#                                                                           #                    
############################################################################# 

function get_dataloader_sim_data(path_trajectories, batch_size, device)
    training_data, intial_conditions = load_data_simulation(path_trajectories)
    training_data = training_data #|> device; 
    intial_conditions = intial_conditions #|> device; 
    println("+++ Creating datagenerator with sample size: ", length(training_data), " +++")
    println("+++ Length of each sample", length(training_data[1]), " +++")
    return DataLoader((training_data, intial_conditions), batchsize = batch_size, rng = random_number_generator, shuffle=true)
end


#############################################################################
#                                                                           #             
#           Writes key parameters of experiment into txt. file              #               
#                                                                           #
#############################################################################

function write_experiment_overview(path_to_overview; experiment_number, zero_init_rel_vel, length_training_traj, number_of_training_samples, dt_train)
    open(path_to_overview, "w") do file
        write(file, "###########################################\n")
        write(file, "##            Overview Training I        ##\n")
        write(file, "###########################################\n\n")
        write(file, string("Experiment Number: ", experiment_number, "\n\n"))
        write(file, string("Zero initial relative velocity: ", zero_init_rel_vel == 1, "\n\n"))
        write(file, string("Length of each training trajectories", length_training_traj, "\n\n"))
        write(file, string("Number of training trajectories", number_of_training_samples, "\n\n"))
        write(file, string("Distance of each training point", dt_train, "\n\n"))
    end
end

#############################################################################
#                                                                           #             
#           Returns all keys of a given hdf5 file                           #               
#                                                                           #
#############################################################################

function get_key_list(path_trajectories)
    trajectory_keys = []
    h5open(path_trajectories, "r") do traj_file
        trajectory_keys = Array(keys(traj_file))
    end
    return trajectory_keys
end

#############################################################################
#                                                                           #             
#           Returns all keys of a given hdf5 file                           #               
#                                                                           #
#############################################################################

function write_losses(losses, path_to_loss_file)
    h5open(path_to_loss_file, "w") do loss_file
        loss_file["losses"] = Array{Float64}(losses)
    end 
end

#############################################################################
#                                                                           #             
#           Writes a simple txt file with given name to given path          #               
#                                                                           #
#############################################################################

function write_txt_with_name(path_to_file, name_of_file)
    open(joinpath(path_to_file, name_of_file), "w") do file
    end
end

#############################################################################
#                                                                           #             
#           New for Daitche                                                 #               
#                                                                           #
#############################################################################

check_if_file_exists(path::AbstractString) = isfile(path)

# ----------------------------
# merge_directory_files_by_list
# ----------------------------
function merge_directory_files_by_list(
    worker::TrajectoryWorker,
    input_list_trajectories::AbstractVector{<:AbstractString},
    input_list_timesteps::AbstractVector{<:AbstractString},
    output_path_trajectories::AbstractString,
    output_path_timesteps::AbstractString,
)
    # trajectories
    h5open(output_path_trajectories, "w") do out
        traj_number = 1
        for fname in input_list_trajectories
            h5open(fname, "r") do inp
                if traj_number == 1
                    out["Parameters"] = read(inp["Parameters"])
                end
                for name in keys(inp)
                    name == "Parameters" && continue
                    out[string(traj_number)] = read(inp[name])
                    traj_number += 1
                end
            end
        end
    end

    # timesteps (assume all identical -> take first)
    h5open(output_path_timesteps, "w") do outt
        h5open(input_list_timesteps[1], "r") do int
            outt["timesteps"] = read(int["timesteps"])
        end
    end

    return nothing
end


# --------------------------------
# split_testdata_into_timespans
# --------------------------------
function split_testdata_into_timespans(
    worker::TrajectoryWorker,
    path_training_timesteps::AbstractString,
    path_extrapolation_trajectories::AbstractString,
    path_testing_timesteps::AbstractString,
    path_testing_trajectories::AbstractString,
)
    # 1) read desired timesteps length from training
    num_train_timesteps = 0
    timesteps_vec = nothing

    h5open(path_training_timesteps, "r") do train_ts
        timesteps_vec = read(train_ts["timesteps"])
        num_train_timesteps = length(timesteps_vec)
    end

    # 2) write testing timesteps file (overwrite)
    h5open(path_testing_timesteps, "w") do test_ts
        test_ts["timesteps"] = timesteps_vec
    end

    # 3) read extrapolation trajectories and clip
    if check_if_file_exists(path_testing_trajectories)
        @warn "Warning: $(path_testing_trajectories) already exists: Overwriting existing file."
    else
        @info "$(path_testing_trajectories) does not exist yet. Creating new file."
    end

    h5open(path_extrapolation_trajectories, "r") do extrapol
        # num_traj = len(keys) - 1 (Parameters)
        num_traj = length(keys(extrapol)) - (haskey(extrapol, "Parameters") ? 1 : 0)

        h5open(path_testing_trajectories, "w") do test_traj
            # copy parameters (dataset)
            if haskey(extrapol, "Parameters")
                test_traj["Parameters"] = read(extrapol["Parameters"])
            else
                test_traj["Parameters"] = ""
            end

            # trajectories are stored as "1", "2", ..., "num_traj"
            for k in 1:num_traj
                key = string(k)
                data = read(extrapol[key])              # matrix Nx6 (or Nx9)
                # clip along time dimension
                # clipped = data[1:num_train_timesteps, :]
                clipped = data[:, 1:num_train_timesteps]
                test_traj[key] = clipped
            end
        end
    end

    return nothing
end