module LigandDiscriminationLearning
using Revise
using Statistics
using Dates
using LinearAlgebra
using ComponentArrays
using Random
using JLD2
using Printf
using NLsolve
using Optim, Optimization, OptimizationEvolutionary
using OptimizationOptimJL
using OptimizationBBO # This contains BBO Differential Evolution
using OptimizationNLopt # This contains NLopt algorithms including LN_SBPLX
using OptimizationOptimisers

import NLopt # For direct NLopt debugging in simplex.jl

using Optimisers, Zygote
using ChainRulesCore # can prob get rid of ChainRulesCore
using SciMLSensitivity
using LineSearches
# using FiniteDiff
using ForwardDiff
include("FlexiFunctions.jl")

using .FlexiFunctions

# for plotting
using CairoMakie

# for testing consistency
using Random

Random.seed!(1234)


export LinearAlgebra, ComponentArrays, FlexiFunctions, Random, JLD2

using .FlexiFunctions

abstract type AbstractModel end # stores model type (for fw and loss) and params
abstract type AbstractClassicalModel <: AbstractModel end 
abstract type AbstractFlexiModel <: AbstractModel end  

@kwdef struct LearningProblem{M<:AbstractModel}
    data::Matrix{Float64} # modified to match data structure
    model::M
    mask::Vector{Bool} # modified to match data structure
    loss_strategy::String = "normalized"
end

export LearningProblem
export CallbackConfig, LearningConstants


# include models
include("model/def_classical_kpxo.jl")
include("model/def_classical_p15.jl")
include("model/def_classical_kpxo_limited.jl")
include("model/def_classical_kpliff.jl")
include("model/def_classical_kpxo_nlsolve.jl")
include("model/def_flexi_kpxo.jl")

# include learning routines and helpers
include("get_loss.jl")
include("learning_routines/base.jl") # CallbackConfig defined in here...
include("learning_routines/diffevol.jl")
include("learning_routines/grad_desc.jl")
include("learning_routines/mixed.jl")

# include other helpers
include("shared_model_functions.jl")
include("simulate_data.jl")
include("plotting.jl")
include("fitting_wrappers.jl")



const asset_dir = "../LigandDiscriminationLocal"


end # module LigandDiscriminationLearning
