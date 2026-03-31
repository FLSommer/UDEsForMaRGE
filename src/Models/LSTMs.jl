module LSTMs 
    using Lux
    include("Models.jl")
    using .Models

    export LSTM 

    struct LSTM{L, C} <: Lux.AbstractLuxContainerLayer{(:lstm_cell, :classifier)}
        lstm_cell::L
        classifier::C
    end
    
    function LSTM(in_dims, hidden_dims_1, out_dims)
        return LSTM(LSTMCell(in_dims => hidden_dims_1), Dense(hidden_dims_1 => out_dims))
    end
    
    function (s::LSTM)(x::AbstractArray{T, 3}, ps, st) where {T}
        x_input, x_rest = Iterators.peel(LuxOps.eachslice(x, Val(2)))
        time_val = x[1] isa Float64 ? x[1] : x[1].value
    
        if isapprox(time_val, 0.0; atol=1e-8)
            lstm_input = x_input
        else
            lstm_input = (x_input, st.carry)
        end
        
        (y, st_carry), st_lstm = s.lstm_cell(lstm_input, ps.lstm_cell, st.lstm_cell)
        y, st_classifier = s.classifier(y, ps.classifier, st.classifier)
       
        st = merge(st, (classifier=st_classifier, lstm_cell=st_lstm, carry=st_carry))
        if x isa Array{Float64, 3} && !(y isa Array{Float64, 3} || y isa Matrix{Float64})      
            return vec(y.value), st
        end
    
        return vec(y), st
    end

end