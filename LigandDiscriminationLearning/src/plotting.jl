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

function plot_rd(data, p_class; save_path = nothing)
   
    kD_list = unique(data[:, 2])
    colors = cgrad(:viridis, length(kD_list); categorical = true)
    # split data by kD values    end
    plotting_dict = Dict{Float64, Tuple{Vector{Float64}, Vector{Float64}}}()
    for kD in kD_list
        data_kD = data[data[:, 2] .== kD, :]
        x = data_kD[:, 1]
        rd = data_kD[:, 3]
        plotting_dict[kD] = (x, rd)
    end

    model = make_ModelClassicalActivation(;)

    fig1 = CairoMakie.Figure(size = (800, 600))
    ax1 = CairoMakie.Axis(fig1[1, 1], xlabel = "x", ylabel = "rd", xscale = log10)
    for (i, kD) in enumerate(kD_list)
        x, rd = plotting_dict[kD]
        # drop nans
        valid_indices = .!isnan.(log10.(x) .+ log10.(rd))
        x = x[valid_indices]
        rd = rd[valid_indices]
        
        # for fit use denser x values
        #x_dense = collect(x[1]:0.01:x[end]) # make this a vector
        x_dense = 10.0 .^ range(-8, -1; length=100)
        # x_dense = vcat(0.0, x_dense) # add 0 dose to the beginning
        kD_dense = kD .* ones(length(x_dense)) # keep same ratio of k_off/kD
        rd_fit = fw(x_dense, kD_dense, p_class, model)

        println("rd: $(rd[1]), $(rd[end])")
       # CairoMakie.lines!(ax1, kD, p15; label = "data", color = :blue)
        CairoMakie.scatter!(ax1, x, rd; label = "kD = $(kD)", color = colors[i]) 
        CairoMakie.lines!(ax1, x_dense, rd_fit; color = colors[i])
    end
    CairoMakie.Legend(fig1[1, 2], ax1, "kD values")
  
    # for fit use denser x values
    # x_dense = collect(x[1]:0.01:x[end]) # make this a vector

    # kD_dense = kD[1] .* ones(length(x_dense)) # keep same ratio of k_off/kD

#     rd_fit = fw(x_dense, kD_dense, p_class, model)
#     fig1 = CairoMakie.Figure(size = (800, 600))
#     ax1 = CairoMakie.Axis(fig1[1, 1], xlabel = "x", ylabel = "rd", xscale = log10, yscale = log10)
#    # CairoMakie.lines!(ax1, kD, p15; label = "data", color = :blue)
#     CairoMakie.scatter!(ax1, x, rd; label = "data", color = :blue)
#     CairoMakie.lines!(ax1, x_dense, rd_fit; label = "fit", color = :red)
    if !isnothing(save_path)
        mkpath(dirname(save_path))
        CairoMakie.save(save_path, fig1)
        println("Saved plot to $save_path")
    end
    return fig1
end