using LigandDiscriminationLearning
using JLD2
using Random

# Random.seed!(1234)
# load in data
savedir = joinpath(LigandDiscriminationLearning.asset_dir, "tests")

@load joinpath(LigandDiscriminationLearning.asset_dir, "data", "sim_data_rd_15_points_5_kD_0.0_noise.jld2") sim_data p_class

# make r-d model
model = LigandDiscriminationLearning.make_ModelClassicalActivation()

ig = model.params_repr_ig

# make r-d LearningProblem
my_prob = LigandDiscriminationLearning.LearningProblem(
    data = sim_data,
    model = model,
    mask = Vector{Bool}(trues(size(sim_data)[1])),
    loss_strategy = "vanilla"
)

# test bbo_learn
result = LigandDiscriminationLearning.bbo_learn(my_prob, ig)

# plot overlay 

fig1 = LigandDiscriminationLearning.plot_rd(sim_data, result.fit_params_derepr; save_path = joinpath(savedir, "sim_data_rd_15_points_5_kD_0.0_noise/bbo_fit.png"))

# kD_list = unique(sim_data[:,2])

# p15_exp = LigandDiscriminationLearning.get_potency(kD_list, result.fit_params_derepr, model)

# kD_dense = 2.0 .^ range(3, 8; length=100)

# p15_interpolated = LigandDiscriminationLearning.get_potency(kD_dense, result.fit_params_derepr, model)

fig2 = LigandDiscriminationLearning.plot_p15_from_rd(sim_data, result.fit_params_derepr, model; save_path = joinpath(savedir, "sim_data_rd_15_points_5_kD_0.0_noise/p15_from_rd_bbo.png"))

fig3 = LigandDiscriminationLearning.plot_loss(result; save_path = joinpath(savedir, "sim_data_rd_15_points_5_kD_0.0_noise/bbo_loss_history.png"))