using LigandDiscriminationLearning
using JLD2

# @load joinpath(LigandDiscriminationLearning.asset_dir, "data", "sim_data_p15_15_points_0.0_noise.jld2") sim_data p_class
savedir = joinpath(LigandDiscriminationLearning.asset_dir, "tests")

# LigandDiscriminationLearning.plot_potency(sim_data, p_class; save_path = joinpath(savedir, "sim_data_p15_15_points_0.0_noise.png"))

@load joinpath(LigandDiscriminationLearning.asset_dir, "data", "sim_data_rd_15_points_5_kD_0.0_noise.jld2") sim_data p_class

LigandDiscriminationLearning.plot_rd(sim_data, p_class; save_path = joinpath(savedir, "sim_data_rd_15_points_5_kD_0.0_noise.png"))