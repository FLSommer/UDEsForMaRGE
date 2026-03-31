module Models
    export AbstractModel

    abstract type AbstractModel end

    function (f::AbstractModel)(args...; kwargs...)
        error("Call-Methode für $(typeof(f)) nicht implementiert.")
    end


end 