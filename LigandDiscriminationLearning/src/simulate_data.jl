# function sim_dose_response()
# end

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