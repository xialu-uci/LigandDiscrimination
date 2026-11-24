using LigandDiscriminationLearning

datadir = joinpath(LigandDiscriminationLearning.asset_dir,"data")
savedir = joinpath(LigandDiscriminationLearning.asset_dir,"exp")

cyto =  "cytotoxic-dose-response.jld2"
helper = "helper-dose-response.jld2"
cd8ko = "cytotoxic-cd8ko-dose-response.jld2"

files = [cyto, helper, cd8ko]
# files = [cyto]

model_constructor = LigandDiscriminationLearning.make_ModelClassicalActivation
learning_routine = LigandDiscriminationLearning.bbo_learn
results = []

for file in files
    @load joinpath(datadir, file) data
    result, my_prob = LigandDiscriminationLearning.fit(data, model_constructor, learning_routine)
    push!(results, result)
    fit_params_derepr = result.fit_params_derepr
    file_end = first(split(file, ".", limit=2))
    fig1 = LigandDiscriminationLearning.plot_rd(data, fit_params_derepr, model_constructor; save_path = joinpath(savedir, "fit_overlay_" * file_end * ".png"))
    fig2 = LigandDiscriminationLearning.plot_p15_from_rd(data, fit_params_derepr, my_prob.model; save_path = joinpath(savedir, "fit_p15_" * file_end * ".png"))
end
