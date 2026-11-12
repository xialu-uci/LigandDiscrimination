# potency data should all be of form: [kD k_off p15]

function plot_potency(data, p_class; save_path = nothing)
    kD = data[:, 1]
    k_off = data[:, 2]
    p15 = data[:, 3]
    model = make_ModelClassicalPotency(;)
    # for fit use denser kD and k_off values
    kD_dense = collect(kD[1]:0.01:kD[end]) # make this a vector

    k_off_dense = kD_dense .* (k_off[1]/kD[1]) # keep same ratio of k_off/kD

    p15_fit = fw(kD_dense, k_off_dense, p_class, model)
    #plt = plot(kD, p15; label="simulated data", xscale=:log10, yscale=:log10, xlabel="kD", ylabel="p15")
    #plot!(kD, p15_fit; label="fit", lw=2)
    fig1 = CairoMakie.Figure(size = (800, 600))
    ax1 = CairoMakie.Axis(fig1[1, 1], xlabel = "kD", ylabel = "p15", xscale = log10, yscale = log10)
   # CairoMakie.lines!(ax1, kD, p15; label = "data", color = :blue)
    CairoMakie.scatter!(ax1, kD, p15; label = "data", color = :blue)
    CairoMakie.lines!(ax1, kD_dense, p15_fit; label = "fit", color = :red)
    if !isnothing(save_path)
        mkpath(dirname(save_path))
        CairoMakie.save(save_path, fig1)
        println("Saved plot to $save_path")
    end
    return fig1
end