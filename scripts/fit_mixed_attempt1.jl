using LigandDiscriminationLearning
using JLD2

datadir  = joinpath(LigandDiscriminationLearning.asset_dir, "data")
savedir  = joinpath(LigandDiscriminationLearning.asset_dir, "tests/12042026/mixed-fit-flexi-kpxo")

cyto   = "cytotoxic-dose-response.jld2"
helper = "helper-dose-response.jld2"
cd8ko  = "cytotoxic-cd8ko-dose-response.jld2"

files = [cyto, helper, cd8ko]

# model_constructor = LigandDiscriminationLearning.make_ModelClassicalLimited
# model_constructor = LigandDiscriminationLearning.make_ModelClassicalActivation
# model_constructor = LigandDiscriminationLearning.make_ModelKPLIFF
# model_constructor = LigandDiscriminationLearning.make_ModelClassActNLSolve
model_constructor = LigandDiscriminationLearning.make_ModelFlexiKPXO
# model_constructors = [LigandDiscriminationLearning.make_ModelClassicalActivation, LigandDiscriminationLearning.make_ModelClassActNLSolve]
# learning_routine  = LigandDiscriminationLearning.bbo_learn
learning_routine  = LigandDiscriminationLearning.mixed_classical_flexi_learn


results = Dict{String,Any}()


# for file in files
#     @load joinpath(datadir, file) data
#     result, my_prob = LigandDiscriminationLearning.fit(data, model_constructor, learning_routine; save_path = joinpath(savedir, "fit_result_" * file))
#     results[file] = result

#     # fit_params_derepr = result.fit_params_derepr
#     # file_end = first(split(file, ".", limit=2))

#     # # Plot against the data that was fit
#     # LigandDiscriminationLearning.plot_rd(
#     #     data, fit_params_derepr, model_constructor;
#     #     save_path = joinpath(savedir, "fit_overlay_" * file_end * ".png"))
#     # LigandDiscriminationLearning.plot_p15_from_rd(
#     #     data, fit_params_derepr, my_prob.model;
#     #     save_path = joinpath(savedir, "fit_p15_" * file_end * ".png"))

#     # # plot loss
#     # LigandDiscriminationLearning.plot_loss(
#     #     result;
#     #     save_path = joinpath(savedir, "fit_loss_" * file_end * ".png"))
# end

# for (file, result) in zip(files, values(results))
    file = cyto
    @load joinpath(datadir, file) data
    @load joinpath(savedir, "fit_result_" * file) result
    model = model_constructor()# LigandDiscriminationLearning.make_ModelClassicalActivation()


    mask = Vector{Bool}(trues(size(data)[1])) # future: can add argument to construct masks

    # make r-d LearningProblem
    my_prob = LigandDiscriminationLearning.LearningProblem(
        data = data,
        model = model,
        mask = mask,
        loss_strategy = "vanilla"
    )
    
    fit_params_derepr = result.fit_params_derepr
    file_end = first(split(file, ".", limit=2))

    # Plot against the data that was fit
    # flexi_mode_history = result.flexi_mode_history
    # # select flexi functions from the end of each epoch, with different colors for each epoch
    # epoch_end_indices = [(last(fmh)) for fmh in flexi_mode_history]
    # epoch_end_flexi_indices = [(last(fmh) - first(fmh)) for fmh in flexi_mode_history]
    # epoch_end_flexi_indices = cumsum(epoch_end_flexi_indices)
    # epoch_loss_history = [result.full_loss_history[i] for i in epoch_end_indices]
    # # best_loss = minimum(epoch_loss_history)
    # best_loss_fmh = flexi_mode_history[argmin(epoch_loss_history)]
    # best_loss_flexi_idx = epoch_end_flexi_indices[argmin(epoch_loss_history)]
    # fit_params_derepr = result.parameter_history[best_loss_flexi_idx]

    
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

    # plot flexi history
    LigandDiscriminationLearning.plot_flexi_history(
        result;
        save_path = joinpath(savedir, "fit_flexi_history_" * file_end * ".png"))
# end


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