using LigandDiscriminationLearning
using ComponentArrays
using CairoMakie



# Overlay plot: simulated points + model fit curve for each k_p
function plot_potency_sweep(datas, p_classes, sweep_values, sweep_name;
                            save_path = nothing)
    model = LigandDiscriminationLearning.make_ModelClassicalPotency(;)

    fig = CairoMakie.Figure(size = (900, 650))
    ax = CairoMakie.Axis(fig[1, 1], xlabel = "kD", ylabel = "p15",
                         xscale = log10, yscale = log10)

    colors = cgrad(:viridis, length(datas); categorical = true)

    for (i, (data, p_class)) in enumerate(zip(datas, p_classes))
        kD = data[:, 1]
        k_off = data[:, 2]
        p15 = data[:, 3]

        # log-spaced dense grid to match the log axes
        kD_dense = 10 .^ range(log10(kD[1]), log10(kD[end]), length = 300)
        k_off_dense = kD_dense .* (k_off[1] / kD[1])
        p15_fit = LigandDiscriminationLearning.fw(kD_dense, k_off_dense, p_class, model)

        label = "$(sweep_name) = $(sweep_values[i])"
        CairoMakie.lines!(ax, kD_dense, p15_fit; color = colors[i], label = label)
        CairoMakie.scatter!(ax, kD, p15; color = colors[i])
    end

    CairoMakie.Legend(fig[1, 2], ax, sweep_name)

    if !isnothing(save_path)
        mkpath(dirname(save_path))
        CairoMakie.save(save_path, fig)
        println("Saved plot to $save_path")
    end
    return fig
end

# save_dir = joinpath(LigandDiscriminationLearning.asset_dir, "data")
plot_dir = joinpath(LigandDiscriminationLearning.asset_dir, "tests")
num_points = 15
noise_level = 0.0

p_base = ComponentArray(
    lambda = 1e-3,
    gamma = 1e-5,
    k_p = 1.0,
    N = 3.0,
    delta = 1e-6
)

# log-spaced k_p between 0.1 and 10
k_p_values = 10 .^ range(-1, 1, length = 7)   

sim_datas_kp = Vector{Any}(undef, length(k_p_values))
p_classes_kp = Vector{Any}(undef, length(k_p_values))

for (i, k_p) in enumerate(k_p_values)
    p = copy(p_base)
    p.k_p = k_p                                 
    sim_datas_kp[i] = LigandDiscriminationLearning.sim_potency(
        num_points, noise_level, p) # no save path, just return the data 
    
    p_classes_kp[i] = p
end


fig1 = plot_potency_sweep(
    sim_datas_kp, p_classes_kp, k_p_values, "k_p";
    save_path = joinpath(plot_dir, "sim_data_p15_kp_sweep.png")
)

lambda_values = 10 .^ range(-4, 1, length = 7)

sim_datas_lambda = Vector{Any}(undef, length(lambda_values))
p_classes_lambda = Vector{Any}(undef, length(lambda_values))

for (i, lambda) in enumerate(lambda_values)
    p = copy(p_base)
    p.lambda = lambda
    sim_datas_lambda[i] = LigandDiscriminationLearning.sim_potency(
        num_points, noise_level, p) # no save path, just return the data 
    
    p_classes_lambda[i] = p
end

fig2 = plot_potency_sweep(
    sim_datas_lambda, p_classes_lambda, lambda_values, "lambda";
    save_path = joinpath(plot_dir, "sim_data_p15_lambda_sweep.png")
)