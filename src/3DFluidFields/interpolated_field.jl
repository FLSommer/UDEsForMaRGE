module InterpolatedField
    using Interpolations
    using HDF5
    using ForwardDiff
    using ProgressBars

    export load_grid!, set_oob_mode!, get_velocity, fluid_field, get_gradient, get_dudt, test_get_index

    # -----------------------------
    # Config
    # -----------------------------
    const DEFAULT_GRID_FILE_PATH = joinpath(@__DIR__, "..", "..", "Data", "shared", "FieldData", "grid_1001.hdf5")

    #MARK: Switch clamp vs. error
    # Out-of-bounds policy:
    #   :zero  -> clamp to domain (keeps values finite; physically questionable but stable)
    #   :error -> throw DomainError when outside domain  
    const OOB_MODE = Ref(:clamp)  # :clamp or :error

    function set_oob_mode!(mode::Symbol)
        @assert mode === :clamp || mode === :error
        OOB_MODE[] = mode
        return nothing
    end

    @inline function _float_index_1d(grid::AbstractVector{<:Real}, x_in::Real)
        N = length(grid)
        @assert N ≥ 2 "Grid must have at least 2 points."

        # out of bounds handling
        if x_in < grid[1]
            if OOB_MODE[] === :error
                throw(DomainError(x_in, "Coordinate below grid minimum"))
            else
                return 1.0
            end
        elseif x_in > grid[end]
            if OOB_MODE[] === :error
                throw(DomainError(x_in, "Coordinate above grid maximum"))
            else
                return float(N)
            end
        end

        # Find i such that grid[i] ≤ x_in ≤ grid[i+1]
        i = searchsortedlast(grid, x_in)
        i = clamp(i, 1, N-1)

        x0 = grid[i]
        x1 = grid[i+1]
        dx = x1 - x0

        # Guard (shouldn't happen for strict increasing grids)
        if dx == 0
            return float(i)
        end

        α = (x_in - x0) / dx
        return float(i) + α
    end


    # -----------------------------
    # Storage (initialized by load_grid!)
    # -----------------------------
    # We keep these as globals for now (fast to get running).
    U = V = W = x = y = z = t = nothing
    x_min = x_max = y_min = y_max = z_min = z_max = nothing
    t_range = Float64[]
    t_min = 0.0
    t_max = 0.0
    num_timesteps = 0
    interpolation_objects = Vector{NTuple{3,Any}}()

    # -----------------------------
    # Utilities
    # -----------------------------
    # -----------------------------------------------------------------------------
    # Snapping helper:
    # - For Float64: snap values extremely close to integer grid indices
    # - For ForwardDiff.Dual (and everything else): do NOTHING
    #   (snapping is non-differentiable and would break AD)
    # -----------------------------------------------------------------------------

    # default fallback: keep value unchanged (works for Dual, BigFloat, etc.)
    @inline snap_to_int_if_close(u; tol=1e-12) = u

    # only snap for plain Float64
    @inline function snap_to_int_if_close(u::Float64; tol=1e-12)
        r = round(u)
        return abs(u - r) ≤ tol ? r : u
    end

    @inline function _check_oob(x_in, y_in, z_in, t_in)
        # assumes mins/maxs already set
        if (x_in < x_min) || (x_in > x_max) ||
           (y_in < y_min) || (y_in > y_max) ||
           (z_in < z_min) || (z_in > z_max) ||
           (t_in < t_min) || (t_in > t_max)
            if OOB_MODE[] == :error
                throw(DomainError((x_in, y_in, z_in, t_in),
                    "Query outside interpolation domain. " *
                    "x∈[$x_min,$x_max], y∈[$y_min,$y_max], z∈[$z_min,$z_max], t∈[$t_min,$t_max]."))
            end
        end
        return nothing
    end

    # map physical coords -> float indices for index-based interpolation
    @inline function map_to_float_indices(x_in, y_in, z_in, t_in)
        x_index = _float_index_1d(x, x_in)
        y_index = _float_index_1d(y, y_in)
        z_index = _float_index_1d(z, z_in)
        t_index = _float_index_1d(t_range, t_in)

        # Optional: keep your snapping (harmless now, also works for Float64 only)
        x_index = snap_to_int_if_close(x_index)
        y_index = snap_to_int_if_close(y_index)
        z_index = snap_to_int_if_close(z_index)
        t_index = snap_to_int_if_close(t_index)

        return x_index, y_index, z_index, t_index
    end

    # fast extraction: HDF5 stored as (t, z, y, x) -> we want (x, y, z)
    @inline function get_data(t_index::Int)
        U_t = @view U[t_index, :, :, :]  # (z,y,x)
        V_t = @view V[t_index, :, :, :]
        W_t = @view W[t_index, :, :, :]

        U_vals = permutedims(U_t, (3, 2, 1)) # (x,y,z)
        V_vals = permutedims(V_t, (3, 2, 1))
        W_vals = permutedims(W_t, (3, 2, 1))

        return U_vals, V_vals, W_vals
    end

    # -----------------------------
    # Loader (mini-patch)
    # -----------------------------
    function load_grid!(grid_path::AbstractString=DEFAULT_GRID_FILE_PATH)
        global U, V, W, x, y, z, t
        global x_min, x_max, y_min, y_max, z_min, z_max
        global t_range, t_min, t_max, num_timesteps
        global interpolation_objects

        println("+++ Using the following hdf5 file path for interpolating the fluid field: ", grid_path)

        U, V, W, x, y, z, t = h5open(grid_path, "r") do h5
            U_ = Float64.(read(h5["U"]))
            V_ = Float64.(read(h5["V"]))
            W_ = Float64.(read(h5["W"]))
            x_ = Float64.(read(h5["x"]))
            y_ = Float64.(read(h5["y"]))
            z_ = Float64.(read(h5["z"]))
            t_ = Float64.(read(h5["t"]))
            (U_, V_, W_, x_, y_, z_, t_)
        end

        # sanitize NaNs
        replace!(U, NaN => 0.0)
        replace!(V, NaN => 0.0)
        replace!(W, NaN => 0.0)

        # bounds
        x_min, x_max = extrema(x)
        y_min, y_max = extrema(y)
        z_min, z_max = extrema(z)

        # IMPORTANT: use given time vector (no reconstruction)
        t_range = collect(t)
        num_timesteps = length(t_range)
        t_min = t_range[1]
        t_max = t_range[end]

        println("Overview: ")
        println("x_min: ", x_min); println("x_max: ", x_max)
        println("y_min: ", y_min); println("y_max: ", y_max)
        println("z_min: ", z_min); println("z_max: ", z_max)
        println("t_min: ", t_min); println("t_max: ", t_max)
        println("Num timesteps: ", num_timesteps)

        interpolation_objects = Vector{NTuple{3,Any}}(undef, num_timesteps)

        println("+++ Start interpolating")
        for i in ProgressBar(1:num_timesteps)
            U_vals, V_vals, W_vals = get_data(i)

            # NOTE: cubic B-spline setup
            itp_u = interpolate(U_vals, BSpline(Cubic(Line(OnGrid()))))
            itp_v = interpolate(V_vals, BSpline(Cubic(Line(OnGrid()))))
            itp_w = interpolate(W_vals, BSpline(Cubic(Line(OnGrid()))))

            interpolation_objects[i] = (itp_u, itp_v, itp_w)
        end
        println("+++ Done interpolating")

        return nothing
    end

    # keep old behavior: load default grid on include
    load_grid!()

    # -----------------------------
    # Public API
    # -----------------------------
    # linear-in-time interpolation between two spatial interpolators
    function get_velocity(_marge_params, x_in, y_in, z_in, t_in)
        x_index, y_index, z_index, t_index = map_to_float_indices(x_in, y_in, z_in, t_in)

        t1 = floor(Int, t_index)
        t1 = clamp(t1, 1, length(t_range) - 1)
        t2 = t1 + 1

        itp_u1, itp_v1, itp_w1 = interpolation_objects[t1]
        itp_u2, itp_v2, itp_w2 = interpolation_objects[t2]

        Δt = t_range[t2] - t_range[t1]
        if Δt == 0
            u = itp_u1(x_index, y_index, z_index)
            v = itp_v1(x_index, y_index, z_index)
            w = itp_w1(x_index, y_index, z_index)
            return u, v, w
        end

        θ = (t_in - t_range[t1]) / Δt

        u1 = itp_u1(x_index, y_index, z_index); u2 = itp_u2(x_index, y_index, z_index)
        v1 = itp_v1(x_index, y_index, z_index); v2 = itp_v2(x_index, y_index, z_index)
        w1 = itp_w1(x_index, y_index, z_index); w2 = itp_w2(x_index, y_index, z_index)

        u = u1 + (u2 - u1) * θ
        v = v1 + (v2 - v1) * θ
        w = w1 + (w2 - w1) * θ

        return u, v, w
    end

    function get_gradient(marge_params, x_in, y_in, z_in, t_in)
        # jacobian wrt x,y,z only (t fixed)
        function velocity_wrapper(pos_vec)
            u, v, w = get_velocity(marge_params, pos_vec[1], pos_vec[2], pos_vec[3], t_in)
            return [u, v, w]  # <-- MUST be an array, not a tuple
        end

        jac = ForwardDiff.jacobian(velocity_wrapper, [x_in, y_in, z_in])

        return jac[1,1], jac[1,2], jac[1,3],
            jac[2,1], jac[2,2], jac[2,3],
            jac[3,1], jac[3,2], jac[3,3]
    end
    function get_dudt(_marge_params, x_in, y_in, z_in, t_in)
        x_index, y_index, z_index, t_index = map_to_float_indices(x_in, y_in, z_in, t_in)

        t1 = floor(Int, t_index)
        t1 = clamp(t1, 1, length(t_range) - 1)
        t2 = t1 + 1

        Δt = t_range[t2] - t_range[t1]
        if Δt == 0
            return 0.0, 0.0, 0.0
        end

        itp_u1, itp_v1, itp_w1 = interpolation_objects[t1]
        itp_u2, itp_v2, itp_w2 = interpolation_objects[t2]

        du_dt = (itp_u2(x_index, y_index, z_index) - itp_u1(x_index, y_index, z_index)) / Δt
        dv_dt = (itp_v2(x_index, y_index, z_index) - itp_v1(x_index, y_index, z_index)) / Δt
        dw_dt = (itp_w2(x_index, y_index, z_index) - itp_w1(x_index, y_index, z_index)) / Δt

        return du_dt, dv_dt, dw_dt
    end

    # marge_params is pseudo; field is already nondim
    function fluid_field(marge_params, u_in, state, p_in, t_in)
        f0_x, f0_y, f0_z = get_velocity(marge_params, p_in["u0"][1], p_in["u0"][2], p_in["u0"][3], t_min)

        u_out, v_out, w_out = get_velocity(marge_params, state[1], state[2], state[3], t_in)
        u1x, u1y, u1z, u2x, u2y, u2z, u3x, u3y, u3z = get_gradient(marge_params, state[1], state[2], state[3], t_in)
        du_dt, dv_dt, dw_dt = get_dudt(marge_params, state[1], state[2], state[3], t_in)

        R = p_in["R"]
        coeff = R - 1.0

        w1 = state[4]
        w2 = state[5]
        w3 = state[6]

        mat_div_x = coeff * du_dt + (coeff * u_out - w1) * u1x + (coeff * v_out - w2) * u1y + (coeff * w_out - w3) * u1z
        mat_div_y = coeff * dv_dt + (coeff * u_out - w1) * u2x + (coeff * v_out - w2) * u2y + (coeff * w_out - w3) * u2z
        mat_div_z = coeff * dw_dt + (coeff * u_out - w1) * u3x + (coeff * v_out - w2) * u3y + (coeff * w_out - w3) * u3z

        return [u_out, v_out, w_out, mat_div_x, mat_div_y, mat_div_z, f0_x, f0_y, f0_z]
    end

    function test_get_index(x_in, y_in, z_in)
        x_index, y_index, z_index, _ = map_to_float_indices(x_in, y_in, z_in, t_range[1])
        itp_u, itp_v, itp_w = interpolation_objects[1]
        u_val = itp_u(x_index, y_index, z_index)
        println("x_index: ", x_index, " - y_index: ", y_index, " - z_index: ", z_index)
        println("u: ", u_val)
        return nothing
    end
end