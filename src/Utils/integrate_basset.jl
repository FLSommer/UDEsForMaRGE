module IntegrateBasset
    using HDF5
    export integrate_basset
    function integrate_basset(path_basset_raw, path_basset_integrated, path_timesteps) 
        h = 0.0
        h5open(path_timesteps, "r") do timesteps_file
            timesteps = Array(timesteps_file["timesteps"])
            h = timesteps[2] - timesteps[1]
            print("Stepwidth: ", h)
        end
        h5open(path_basset_raw, "r") do basset_raw
            g_raw = HDF5.root(basset_raw)
            h5open(path_basset_integrated, "w") do basset_integrated
                basset_integrated["Parameters"] = Array(basset_raw["Parameters"])
                for key in keys(g_raw)
                    if string(key) != "Parameters"
                        #
                        # Copy one Dataset
                        raw_values = read(g_raw[key])
                        output_matrix = zeros(9, size(g_raw[key])[2])
                        #
                        # read 
                        #
                        output_matrix[1, 1] = raw_values[1, 1]
                        output_matrix[2, 1] = raw_values[2, 1]
                        output_matrix[3, 1] = raw_values[3, 1]

                        output_matrix[4, 1] = raw_values[4, 1]
                        output_matrix[5, 1] = raw_values[5, 1]
                        output_matrix[6, 1] = raw_values[6, 1]

                        sum_1 = 0.0
                        sum_2 = 0.0
                        sum_3 = 0.0

                        b_1_last = 0.0
                        b_2_last = 0.0
                        b_3_last = 0.0

                        for line in 2:size(g_raw[key])[2]
                            output_matrix[1, line] = raw_values[1, line]
                            output_matrix[2, line] = raw_values[2, line]
                            output_matrix[3, line] = raw_values[3, line]

                            output_matrix[4, line] = raw_values[4, line]
                            output_matrix[5, line] = raw_values[5, line]
                            output_matrix[6, line] = raw_values[6, line]                           

                            b_1 = raw_values[7, line]
                            b_2 = raw_values[8, line]
                            b_3 = raw_values[9, line]

                            sum_1 += ((b_1 + b_1_last) / 2) * h
                            sum_2 += ((b_2 + b_2_last) / 2) * h
                            sum_3 += ((b_3 + b_3_last) / 2) * h

                            b_1_last = b_1
                            b_2_last = b_2
                            b_3_last = b_3


                            output_matrix[7, line] = sum_1
                            output_matrix[8, line] = sum_2
                            output_matrix[9, line] = sum_3

                        end
                        #
                        # Write in new hdf5
                        #
                        basset_integrated[key] = output_matrix
                    end
                end
            end
        end
    end
end