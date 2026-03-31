module FNNs
    using Lux
    include("Models.jl")
    using .Models
    export FNN

    struct FNN <: AbstractModel
        fnn::Lux.Chain
    end

    function FNN()
        activation_func1(x) = tanh.(x)
        return Lux.Chain(
            Lux.Dense(19,64,activation_func1), 
            Lux.Dense(64,64,activation_func1),   
            Lux.Dense(64,64,activation_func1),   
            Lux.Dense(64,64,activation_func1), 
            Lux.Dense(64,3) 
        )
    end

    function(model::FNN)(x, ps, st)
        return model.fnn(x, ps, st)
    end 

end