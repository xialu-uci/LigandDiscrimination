struct ModelClassicalPotency <: AbstractClassicalModel
    p_classical_derepresented_ig::ComponentArray{Float64} # classical parameters
    p_derepresented_lowerbounds::ComponentArray{Float64} # lower bounds for derepresented parameters
    p_derepresented_upperbounds::ComponentArray{Float64} # upper bounds for derepresented parameters
    u0::Vector{Float64}  # Not used for algebraic model, but kept for compatibility for now...
    params_repr_ig::ComponentArray{Float64} # biophysical parameters mapped to spaces suitable for optimization # log, logit, sqrt transforms
    params_derepresented_ig::ComponentArray{Float64}
    
end

# TODO: remove params not used in potency model
function make_ModelClassicalPotency(;)
   # close initial guess 
    p_classical_derepresented_ig = ComponentArray(
        lambda = 1e-2, # threshold parameter dictating how much C_N is needed relative to total num receptors to trigger a response
        gamma = 1e-5, # scaling factor for potency (since measured potency should only be proportional to true potency, real number of receptors and ligands unknown)
        # ?k_off = , # off rate of ligand-receptor binding
        k_p = 1.0, # rate of proofreading step
        N = 2.0, # number of proofreading steps
        delta = 1e-6 # scaling factor for KD (KD = delta * k_off / k_on)
    )

    # p_extra_derepresented_ig = ComponentArray(
    #     extraCD2 = 0.97,
    #     extraPD1 = 70.0
    # )


    # tight bounds around true params

    p_derepresented_lowerbounds = ComponentArray(
       lambda = 1e-4, # threshold parameter dictating how much C_N is needed relative to total num receptors to trigger a response
        gamma = 1e-6, # scaling factor for potency (since measured potency should only be proportional to true potency, real number of receptors and ligands unknown)
        # k_off = 1e-3, # off rate of ligand-receptor binding
        k_p = 1e-1, # rate of proofreading step
        N = 0.0, # number of proofreading steps
        delta = 1e-7 # scaling factor for KD (KD = delta * k_off / k_on)
    )

    # p_extra_derepresented_lowerbounds = ComponentArray(
    #     extraCD2 = p_classical_derepresented_lowerbounds.O1max,
    #     extraPD1 = p_classical_derepresented_lowerbounds.O2max
    # )


    p_derepresented_upperbounds = ComponentArray(
        lambda = 1e0, # threshold parameter dictating how much C_N is needed relative to total num receptors to trigger a response
        gamma = 1e-4, # scaling factor for potency (since measured potency should only be proportional to true potency, real number of receptors and ligands unknown)
        # k_off = 1e3, # off rate of ligand-receptor binding
        k_p = 1e1, # rate of proofreading step
        N = 4.0, # number of proofreading steps
        delta = 1e-5 # scaling factor for KD (KD = delta * k_off / k_on)
    )

    u0 = [0.0] # not used for algebraic model, but kept for compatibility for now...

    params_repr_ig = ComponentArray(
        p_classical=represent_on_type(p_classical_derepresented_ig, ModelClassicalPotency),
        # p_extra = represent_on_type(p_extra_derepresented_ig, ModelCombiClassic)
        # no flex
    )

    params_derepresented_ig = ComponentArray(
        p_classical=deepcopy(p_classical_derepresented_ig),
       # p_extra = deepcopy(p_extra_derepresented_ig)
        # no flex
        
    )
    
    


    return ModelClassicalPotency(
        p_classical_derepresented_ig,
       # p_extra_derepresented_ig?
        p_derepresented_lowerbounds,
        p_derepresented_upperbounds,
        u0,
        params_repr_ig,
        params_derepresented_ig,
        
    )
end

# TODO: modify to return p15
function fw(kD::Vector{Float64}, k_off::Vector{Float64}, p_class, model::ModelClassicalPotency; gradient_mode = false)
    # p_class should just be params_derepresented_ig.p_classical

    #fI, alpha, tT, g1, k_on_2d, kP, nKP, lambdaX, nC, XO1, O1max, O2max = p_class
    lambda, gamma, k_p, N, delta = p_class
    
    # using hat lambda, hat deltta
    # p15 = []
    multiplier = lambda *(1 .+ k_off/k_p) .^ N
    p15 = multiplier .* (1 .- (delta ./ (lambda*(1 .+ k_off/k_p) .^ N .-(1/gamma))) .* kD) # make sure dimensions work
    # p15 = lambda *(1 + k_off/k_p)^N/gamma *(ones(length(kD)) - (delta/lambda*(1+k_off/k_p)^N-1)*kD) # make sure dimensions work

    return p15
end



# TODO: get rid of intPoints for now?, get rid of params not used in potency model
function represent_on_type(p_derepresented, model_by_type::Type{ModelClassicalPotency})
    # initial transformations, subject to change
   return ComponentArray(
        # fI=log(p_derepresented.fI),  # log
       lambda = log(p_derepresented.lambda),  # log
        gamma=log(p_derepresented.gamma),  # log
        # k_off=log(p_derepresented.k_off),  # log
        k_p=log(p_derepresented.k_p),  # log
        N=sqrt(p_derepresented.N),  # sqrt
        delta=log(p_derepresented.delta)  # log
    )
    
end


# TODO: get rid of intPoints for now?, get rid of params not used in potency model
function derepresent(p_repr, model::ModelClassicalPotency)
    return ComponentArray(
        # fI=exp(p_repr.fI),  # log
        lambda=exp(p_repr.lambda),  # log
        gamma=exp(p_repr.gamma),  # log
        # k_off=exp(p_repr.k_off),  # log
        k_p=exp(p_repr.k_p),  # log
        N=(p_repr.N)^2,  # sqrt
        delta=exp(p_repr.delta)  # log
    )
end