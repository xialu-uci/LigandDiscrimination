using LigandDiscriminationLearning
using ComponentArrays

save_dir = joinpath(LigandDiscriminationLearning.asset_dir, "data")
# num_points = 15
# noise_level = 0.0
# p_classical_derepresented_ig = ComponentArray(
#         lambda = 1e-3, # threshold parameter dictating how much C_N is needed relative to total num receptors to trigger a response
#         gamma = 1e-5, # scaling factor for potency (since measured potency should only be proportional to true potency, real number of receptors and ligands unknown)
#         # ?k_off = , # off rate of ligand-receptor binding
#         k_p = 1.0, # rate of proofreading step
#         N = 3.0, # number of proofreading steps
#         delta = 1e-6 # scaling factor for KD (KD = delta * k_off / k_on)
#     )

# save_name = "sim_data_p15_$(num_points)_points_$(noise_level)_noise.jld2"

# sim_data = LigandDiscriminationLearning.sim_potency(num_points, noise_level, p_classical_derepresented_ig; save_path = joinpath(save_dir, save_name))
num_x = 15
num_kD = 5
noise_level = 0.0
p_classical_derepresented_ig = ComponentArray(
       
       alpha=2e6,
        tT=600,
        g1=0.8,
        k_on_2d=16, #(12,16)
        kP=0.7, #(0.3,0.7)
        nKP=2.7, 
        lambdaX=1e-2, #(0.03,0.1)
        nC=1.5, #(1.5,2.5)
        XO1=1e-1, #(0.3,0.7)
        O1max=0.95, #(0.7,1.0)
       
    )

sim_data_rd = LigandDiscriminationLearning.sim_dose_response(num_kD, num_x, noise_level, p_classical_derepresented_ig; save_path = joinpath(save_dir, "sim_data_rd_$(num_x)_points_$(num_kD)_kD_$(noise_level)_noise.jld2"))
println(sim_data_rd)