module VortexOmegaTZNondim

    export fluid_field
    omega_0 = 1.0
    alpha = 0.2

    function omega_z(z, t)
        return omega_0 + alpha * (sin(z) ^  2) * (cos(t) ^ 2)
    end

    function omega_prime_z(z, t)
        return 2 * alpha * sin(z) * cos(z) * (cos(t) ^ 2)
    end

    function omega_prime_t(z, t)
        return -2 * alpha * (sin(z) ^ 2) * sin(t) * cos(t) 
    end

    function get_velocity_vortex_3d(marge_params, x, y, z, t)
        char_vel = marge_params.char_vel
        char_time = marge_params.char_time
        char_length = char_vel * char_time

        u1 = -y * char_length * omega_z(z * char_length, t * char_time)
        u2 = x * char_length * omega_z(z * char_length, t * char_time)
        u3 = 0.0
        return u1 / char_vel, u2 / char_vel, u3 / char_vel
    end

    function get_gradient_vortex_3d(marge_params, x, y, z, t)
        char_vel = marge_params.char_vel
        char_time = marge_params.char_time
        char_length = char_vel * char_time
        nondim_factor = (char_length / char_vel)
        u1x = 0.0 * nondim_factor 
        u1y = -1.0 * omega_z(z * char_length, t * char_time) * nondim_factor
        u1z = -y * char_length * omega_prime_z(z * char_length, t * char_time) * nondim_factor
        u2x = 1.0 * omega_z(z * char_length, t * char_time) * nondim_factor
        u2y = 0.0 * nondim_factor
        u2z = x * char_length * omega_prime_z(z * char_length, t * char_time) * nondim_factor
        u3x = 0.0 * nondim_factor
        u3y = 0.0 * nondim_factor
        u3z = 0.0 * nondim_factor
        return u1x, u1y, u1z, u2x, u2y, u2z, u3x, u3y, u3z
    end

    function get_dudt_vortex_3d(marge_params, x, y, z, t)
        char_vel = marge_params.char_vel
        char_time = marge_params.char_time
        char_length = char_vel * char_time
        nondim_factor = (char_time / char_vel)
        u1t = -y * char_length * omega_prime_t(z * char_length, t * char_time) * nondim_factor
        u2t = x * char_length * omega_prime_t(z * char_length, t * char_time) * nondim_factor
        u3t = 0.0
        return u1t, u2t, u3t
    end

    function get_dudt(marge_params, x, y, z, t)
        char_vel = marge_params.char_vel
        char_time = marge_params.char_time
        char_length = char_vel * char_time
        nondim_factor = (char_time / char_vel)
        u1t = -y * char_length * omega_prime_t(z * char_length, t * char_time) * nondim_factor
        u2t = x * char_length * omega_prime_t(z * char_length, t * char_time) * nondim_factor
        u3t = 0.0
        return u1t, u2t, u3t
    end

    function fluid_field(marge_params, u_in, x_in, p_in, t_in) 
        f0_x, f0_y, f0_z = get_velocity_vortex_3d(marge_params, p_in["u0"][1], p_in["u0"][2],p_in["u0"][3], 0.0)
        u_out , v_out, z_out = get_velocity_vortex_3d(marge_params, x_in[1], x_in[2], x_in[3], t_in)
        u1x, u1y, u1z, u2x, u2y, u2z, u3x, u3y, u3z = get_gradient_vortex_3d(marge_params, x_in[1], x_in[2], x_in[3], t_in)
        du_dt, dv_dt, dz_dt = get_dudt_vortex_3d(marge_params, x_in[1], x_in[2], x_in[3], t_in)
        
        R = p_in["R"]
        
        coeff = R - 1.0
        
        w1 = x_in[4] 
        w2 = x_in[5]
        w3 = x_in[6] 

        # material derivative: 
        gradu_x = coeff*du_dt + (coeff * u_out - w1) * u1x  + (coeff * v_out - w2) * u1y + (coeff * z_out - w3) * u1z
        gradu_y = coeff * dv_dt + (coeff * u_out - w1) * u2x  + (coeff * v_out - w2) * u2y + (coeff * z_out - w3) * u2z
        gradu_z = coeff * dz_dt + (coeff * u_out - w1) * u3x  + (coeff * v_out - w2) * u3y + (coeff * z_out - w3) * u3z 

        mat_div_x = gradu_x
        mat_div_y = gradu_y
        mat_div_z = gradu_z

        return [u_out,v_out,z_out, mat_div_x, mat_div_y, mat_div_z, f0_x, f0_y, f0_z]
    end

end