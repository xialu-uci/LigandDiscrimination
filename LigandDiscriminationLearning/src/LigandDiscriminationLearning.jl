module LigandDiscriminationLearning

# greet() = print("Hello World!")
using Revise
using Statistics
using Dates
using LinearAlgebra
using ComponentArrays
using Random
using JLD2
using Printf
using Zygote
using CairoMakie
# using Optim, Optimization, OptimizationEvolutionary
# using OptimizationOptimJL
# using OptimizationBBO # This contains BBO Differential Evolution
# using OptimizationNLopt # This contains NLopt algorithms including LN_SBPLX
# import NLopt # For direct NLopt debugging in simplex.jl

# using Optimisers # , Zygote
# # using ChainRulesCore # can prob get rid of ChainRulesCore
# # using SciMLSensitivity
# using LineSearches
# # using FiniteDiff
# # using ForwardDiff
include("FlexiFunctions.jl")

using .FlexiFunctions

abstract type AbstractModel end # stores model type (for fw and loss) and params
abstract type AbstractClassicalModel <: AbstractModel end 
abstract type AbstractFlexiModel <: AbstractModel end  

# include models
include("model/def_classical_activation.jl")
include("model/def_classical_p15.jl")

# include other helpers
include("simulate_data.jl")
include("plotting.jl")

const asset_dir = "../LigandDiscriminationLocal"


end # module LigandDiscriminationLearning
