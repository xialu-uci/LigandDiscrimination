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

# for labeling
function params_string(p_class; digits = 3)
    ks = collect(keys(p_class))
    w = maximum(length ∘ string, ks)
    join(
        [rpad(string(k), w) * " = " * string(round(p_class[k]; sigdigits = digits)) for k in ks],
        "\n",
    )
end

function plot_rd(data, p_derepr, model_constructor; save_path = nothing)
    println(p_derepr)
    p_class = p_derepr.p_classical
   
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

    model = model_constructor(;)

    fig1 = CairoMakie.Figure(size = (800, 600))
    ax1 = CairoMakie.Axis(fig1[1, 1], xlabel = "x", ylabel = "rd", xscale = log10)
    for (i, kD) in enumerate(kD_list)
        x, rd = plotting_dict[kD]
        # drop nans
        valid_indices = .!isinf.(log10.(x) .+ log10.(rd))
        x = x[valid_indices]
        rd = rd[valid_indices]
        # println(x)
        # println(valid_indices)
        # for fit use denser x values
        #x_dense = collect(x[1]:0.01:x[end]) # make this a vector
        x_dense = 10.0 .^ range(log10(minimum(x)), log10(maximum(x)); length=100)
        # x_dense = vcat(0.0, x_dense) # add 0 dose to the beginning
        kD_dense = kD .* ones(length(x_dense)) 
        rd_fit = fw(x_dense, kD_dense, p_class, model)

        println("rd: $(rd[1]), $(rd[end])")
       # CairoMakie.lines!(ax1, kD, p15; label = "data", color = :blue)
        CairoMakie.scatter!(ax1, x, rd; label = "kD = $(kD)", color = colors[i]) 
        CairoMakie.lines!(ax1, x_dense, rd_fit; color = colors[i])
    end
    CairoMakie.Legend(fig1[1, 2], ax1, "kD values")
    CairoMakie.Label(
    fig1[2, 2], params_string(p_class);
    halign = :left, valign = :top, font = "DejaVu Sans Mono", fontsize = 12, tellwidth = false,
)
  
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

function plot_p15_from_rd(data, p_derepr, model; save_path= nothing)
    p_class = p_derepr.p_classical

    kD_list = unique(data[:,2])

    p15 = LigandDiscriminationLearning.get_potency(kD_list, p_class, model)[:,2]

    # min_kD = minimum(kD_list)
    

    kD_dense = 2.0 .^ range(log2(minimum(kD_list)), log2(maximum(kD_list)); length=100)

    p15_fit = LigandDiscriminationLearning.get_potency(kD_dense, p_class, model)[:,2]

    # masks for finite p15s 

    data_finite_mask = isfinite.(p15) .& (p15 .> 0)
    fit_finite_mask  = isfinite.(p15_fit) .& (p15_fit .> 0)


    fig1 = CairoMakie.Figure(size = (800, 600))
    ax1 = CairoMakie.Axis(fig1[1, 1], xlabel = "kD", ylabel = "p15", xscale = log10, yscale = log10)
   # CairoMakie.lines!(ax1, kD, p15; label = "data", color = :blue)
    CairoMakie.scatter!(ax1, kD_list[data_finite_mask], p15[data_finite_mask]; label = "data (extracted feature)", color = :blue)
    CairoMakie.lines!(ax1, kD_dense[fit_finite_mask], p15_fit[fit_finite_mask]; label = "fit", color = :red)
    if !isnothing(save_path)
        mkpath(dirname(save_path))
        CairoMakie.save(save_path, fig1)
        println("Saved plot to $save_path")
    end
    return fig1
end

function plot_loss(result; save_path = nothing)
    loss_history = result isa AbstractVector ? result : result.loss_history
    losses = Float64.(collect(loss_history))

    # Drop non-finite values (Inf/NaN) so the plot and log scale don't break
    iters = findall(isfinite, losses)
    vals = losses[iters]

    isempty(vals) && error("loss_history contains no finite values to plot")

    # Running best loss, which is what the optimizer actually cares about
    best_so_far = accumulate(min, vals)

    # Log scale requires strictly positive values
    use_log = all(>(0), vals)

    fig = CairoMakie.Figure(size = (800, 500))
    ax = CairoMakie.Axis(fig[1, 1];
        xlabel = "Iteration",
        ylabel = "Loss",
        title = "BBO training loss",
        yscale = use_log ? log10 : identity,
    )

    CairoMakie.lines!(ax, iters, vals; label = "Loss", linewidth = 1.5, color = (:steelblue, 0.6))
    # CairoMakie.lines!(ax, iters, best_so_far; label = "Best so far", linewidth = 2.5, color = :crimson)
    CairoMakie.axislegend(ax; position = :rt)

    # Annotate final and best values
    final_loss = vals[end]
    best_loss = best_so_far[end]
    CairoMakie.Label(fig[2, 1],
        "Final loss: $(round(final_loss; sigdigits = 4))   |   Best loss: $(round(best_loss; sigdigits = 4))   |   Iterations: $(length(losses))";
        fontsize = 12, tellwidth = false)

    if save_path !== nothing
        CairoMakie.save(save_path, fig)
        println("Saved loss plot to $save_path")
    end

    return fig
end