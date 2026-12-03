using LigandDiscriminationLearning
using JLD2

datadir  = joinpath(LigandDiscriminationLearning.asset_dir, "data")
basedir  = joinpath(LigandDiscriminationLearning.asset_dir, "tests/12032026/compare-nlsolve-class-act")

cyto   = "cytotoxic-dose-response.jld2"
helper = "helper-dose-response.jld2"
cd8ko  = "cytotoxic-cd8ko-dose-response.jld2"

files = [cyto, helper, cd8ko]

# model_constructor = LigandDiscriminationLearning.make_ModelClassicalLimited
# model_constructor = LigandDiscriminationLearning.make_ModelClassicalActivation
# model_constructor = LigandDiscriminationLearning.make_ModelKPLIFF
# model_constructor = LigandDiscriminationLearning.make_ModelClassActNLSolve
model_constructors = [LigandDiscriminationLearning.make_ModelClassicalActivation, LigandDiscriminationLearning.make_ModelClassActNLSolve]
learning_routine  = LigandDiscriminationLearning.bbo_learn

const KD = Dict(
    "9V" => 1.2,
    "6V" => 3.5,
    "3Y" => 10.4,
    "6T" => 27.6,
    "4D" => 41.8,
    "4A" => 62.3,
    "5Y" => 157.7,
)
# I think there is a typo here and that the k_off in numerator should be k_on
# Drop rows whose kD (column 2) matches the excluded ligand's kD
function kd_exclusion(data, kd_key)
    kd_val = KD[kd_key]
    return data[data[:, 2] .!= kd_val, :]
end

# (label, kd_key or nothing) -> directory name
# "all-kd" for the full dataset, "excluding-<kD value>" for each exclusion
conditions = Any[("all-kd", nothing)]
for key in keys(KD)
    push!(conditions, ("excluding-$key", key))
end

results = Dict{Tuple{String,String},Any}()

for model_constructor in model_constructors
    # just individualy fit files to model, no exclusions
    model_name = chopprefix(string(model_constructor), "make_Model") # take the part of function name after "Model"
    savedir = joinpath(basedir, model_name)
    # mkpath(savedir)
    for file in files
        @load joinpath(datadir, file) data
        result, my_prob = LigandDiscriminationLearning.fit(data, model_constructor, learning_routine)
        results[("all-kd", file)] = result

        fit_params_derepr = result.fit_params_derepr
        file_end = first(split(file, ".", limit=2))

        # Plot against the data that was fit
        LigandDiscriminationLearning.plot_rd(
            data, fit_params_derepr, model_constructor;
            save_path = joinpath(savedir, "fit_overlay_" * file_end * ".png"))
        LigandDiscriminationLearning.plot_p15_from_rd(
            data, fit_params_derepr, my_prob.model;
            save_path = joinpath(savedir, "fit_p15_" * file_end * ".png"))

        # plot loss
        LigandDiscriminationLearning.plot_loss(
            result;
            save_path = joinpath(savedir, "fit_loss_" * file_end * ".png"))
    end
end

# excluding some ligands to see if can fit better
# for (label, kd_key) in conditions
#     savedir = joinpath(basedir, label)
#     mkpath(savedir)

#     for file in files
#         @load joinpath(datadir, file) data
#         fit_data = isnothing(kd_key) ? data : kd_exclusion(data, kd_key)

#         result, my_prob = LigandDiscriminationLearning.fit(fit_data, model_constructor, learning_routine)
#         results[(label, file)] = result

#         fit_params_derepr = result.fit_params_derepr
#         file_end = first(split(file, ".", limit=2))

#         # Plot against the data that was fit
#         LigandDiscriminationLearning.plot_rd(
#             fit_data, fit_params_derepr, model_constructor;
#             save_path = joinpath(savedir, "fit_overlay_" * file_end * ".png"))
#         LigandDiscriminationLearning.plot_p15_from_rd(
#             fit_data, fit_params_derepr, my_prob.model;
#             save_path = joinpath(savedir, "fit_p15_" * file_end * ".png"))
#     end
# end

#cutting off higher pMHC conc to get rid of nonmonotonicity in the dose response curves
# for file in files

#     @load joinpath(datadir, file) data
#     fit_data = data[data[:, 1] .≤ 1e1, :]

#     result, my_prob = LigandDiscriminationLearning.fit(fit_data, model_constructor, learning_routine)
#             # results[(label, file)] = result

#     fit_params_derepr = result.fit_params_derepr
#     file_end = first(split(file, ".", limit=2))

#     # Plot against the data that was fit
#     LigandDiscriminationLearning.plot_rd(
#         fit_data, fit_params_derepr, model_constructor;
#         save_path = joinpath(savedir, "fit_overlay_" * file_end * ".png"))
#     LigandDiscriminationLearning.plot_p15_from_rd(
#         fit_data, fit_params_derepr, my_prob.model;
#         save_path = joinpath(savedir, "fit_p15_" * file_end * ".png"))

# end