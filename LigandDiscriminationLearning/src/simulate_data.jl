# dose response = activation
function sim_dose_response(num_kD, num_doses, noise_level, p_class; save_path = nothing)
    kD = 2.0 .^ range(3, 8; length=num_kD)
    x = 10.0 .^ range(-8, -1; length=(num_doses - 1)) # want all of these for each kD
    x = vcat(0.0, x) # add 0 dose to the beginning
    kD = repeat(kD, inner=num_doses) # repeat each kD for each dose
    x = repeat(x, outer=num_kD) # repeat each x for each kD
    # k_on = 5e-2
    # k_off = kD .* k_on
    model = make_ModelClassicalActivation(;)
    dose_response = fw(x, kD, p_class, model) # no k_off needed for dose response, just kD and p_class
    dose_response_noisy = dose_response .+ noise_level * randn(length(dose_response))
    sim_data = [kD x dose_response_noisy]
    if !isnothing(save_path)
        mkpath(dirname(save_path))
        @save save_path sim_data p_class
        println("Saved sim_data and p_class to $save_path")
    end
    return sim_data
end

# potency = p15
function sim_potency(num_points, noise_level, p_class; save_path = nothing)
    kD = 10.0 .^ range(-1, 3; length=num_points)
    k_on = 5e-2
    k_off = kD .* k_on
    model = make_ModelClassicalPotency(;)
    p15 = fw(kD, k_off, p_class, model)
    p15_noisy = p15 .+ noise_level * randn(length(p15))
    sim_data = [kD k_off p15_noisy]
    if !isnothing(save_path)
        mkpath(dirname(save_path))
        @save save_path sim_data p_class
        println("Saved sim_data and p_class to $save_path")
    end
    return sim_data
    #basically I want to use fw(model::ModelClassicalPotency)
end