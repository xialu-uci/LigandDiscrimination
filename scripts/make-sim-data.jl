using LigandDiscriminationLearning
using ComponentArrays

save_dir = joinpath(LigandDiscriminationLearning.asset_dir, "data")
num_points = 15
noise_level = 0.0
p_classical_derepresented_ig = ComponentArray(
        lambda = 1e-3, # threshold parameter dictating how much C_N is needed relative to total num receptors to trigger a response
        gamma = 1e-5, # scaling factor for potency (since measured potency should only be proportional to true potency, real number of receptors and ligands unknown)
        # ?k_off = , # off rate of ligand-receptor binding
        k_p = 1.0, # rate of proofreading step
        N = 3.0, # number of proofreading steps
        delta = 1e-6 # scaling factor for KD (KD = delta * k_off / k_on)
    )

save_name = "sim_data_p15_$(num_points)_points_$(noise_level)_noise.jld2"

sim_data = LigandDiscriminationLearning.sim_potency(num_points, noise_level, p_classical_derepresented_ig; save_path = joinpath(save_dir, save_name))

println(sim_data)