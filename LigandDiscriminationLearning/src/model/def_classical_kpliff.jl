struct ModelClassicalKPLIFF <: AbstractClassicalModel
    p_classical_derepresented_ig::ComponentArray{Float64} # classical parameters
    p_derepresented_lowerbounds::ComponentArray{Float64} # lower bounds for derepresented parameters
    p_derepresented_upperbounds::ComponentArray{Float64} # upper bounds for derepresented parameters
    u0::Vector{Float64}  # Not used for algebraic model, but kept for compatibility for now...
    params_repr_ig::ComponentArray{Float64} # biophysical parameters mapped to spaces suitable for optimization # log, logit, sqrt transforms
    params_derepresented_ig::ComponentArray{Float64}
    
end

# for now CN is C1 # add back nKP
function make_ModelClassicalKPLIFF(;)
   # close initial guess 
    p_classical_derepresented_ig = ComponentArray(
        # fI=0.5,
        # binding
        alpha=1.9e6,
        tT=600,
        g1=0.8,
        k_on_2d=14.0, #(12,16)
        # proofreading w limited signaling
        kP=0.5, #(0.3,0.7)
        nKP=2.0, #(1.5,2.5)
        phi = 0.5, # phi is the rate that C_N becomes nonsignaling complex C_N-
        # iff
        lambda=0.08, #(0.03,0.1) C_N activates Y
        delta=0.1, # C_N inhibits P
        mu = 0.5, # Y activates P
        yT= 300, # total amount of activator y
        pT = 0.95, # basically o1 max
        p_up = 0.5, # base activation of P in absence of Y and C_N
        p_deg = 0.5, # degradation rate of P
        y_up = 0.5, # base activation of Y in absence of C_N
        y_deg = 0.5 # degradation rate of Y

        
        
    )


    # tight bounds around true params

    p_derepresented_lowerbounds = ComponentArray(
        # fI=1e-5, # don't let this be zero 
        alpha=1.0,
        tT=1e-5,
        g1=1e-5,
        k_on_2d=1e-5,
        kP=1e-3,
        nKP=1.0,
        phi = 1e-3,
        lambda=1e-5,
        delta=1e-5,
        mu = 1e-3,
        yT=10,
        pT = 0.1,
        p_up = 1e-5,
        p_deg = 1e-5,
        y_up = 1e-5,
        y_deg = 1e-5
    )

   


    p_derepresented_upperbounds = ComponentArray(
        # fI= 1.0,
        alpha=1e9,
        tT=1000.0,
        g1=1e4,
        k_on_2d=100.0,
        kP=1e2,
        nKP = 4.0,
        phi = 1e3,
        lambda=1000.0,
        delta=1000.0,
        mu = 1e2,
        yT=1000.0,
        pT = 1.0,
        p_up = 1e5,
        p_deg = 1e5,
        y_up = 1e5,
        y_deg = 1e5
        # O2max=200.0,
        # O2max=0.0
        # extraCD2 = 1.0; # have to change how handling later
        # extraPD1 = 200.0
    )

    
    u0 = [0.0]

    params_repr_ig = ComponentArray(
        p_classical=represent_on_type(p_classical_derepresented_ig, ModelClassicalKPLIFF),
        # p_extra = represent_on_type(p_extra_derepresented_ig, ModelCombiClassic)
        # no flex
    )

    params_derepresented_ig = ComponentArray(
        p_classical=deepcopy(p_classical_derepresented_ig),
       # p_extra = deepcopy(p_extra_derepresented_ig)
        # no flex
        
    )
    
    


    return ModelKPLIFF(
        p_classical_derepresented_ig,
        p_derepresented_lowerbounds,
        p_derepresented_upperbounds,
        u0,
        params_repr_ig,
        params_derepresented_ig,
        
    )
end

function fw(x::Vector{Float64}, kD::Vector{Float64}, p_class, model::ModelClassicalKPLIFF; gradient_mode = false)


    alpha, tT, g1, k_on_2d, kP, nKP, phi, lambda, delta, mu, yT,pT, p_up, p_deg, y_up, y_deg = p_class

    k_ratio = g1 / k_on_2d .* kD
    k_off = g1 .* kD

    CT = 0.5*(alpha * x .+ tT .+ (k_ratio).- sqrt.((alpha * x .+ tT .+ (k_ratio)).^2 .- 4 * alpha * tT * x ))
    
    CN = (1 ./(phi .+ k_off ./ kP)) .* (k_off ./ (k_off .+ kP)) .^ (nKP-1.0) .* (k_off)./(k_off .+ kP) .* CT 
   
    Y = yT * (y_up .+ lambda * CN) ./ (y_up .+ lambda * CN .+ y_deg)
    P = pT * (p_up .+ delta * Y) ./ (p_up .+ delta * Y .+ p_deg .+ mu * CN) # P is basically O1 here

    # println(length(O1))

    return P
end

function get_potency(kD_list::Vector{Float64}, p_class, model::ModelClassicalKPLIFF; potency_threshold = .15, xmin = 1e-8, xmax = 1e-1, num_points = 1000)
    # if logbase == 2
    #     logfunction = log2
    # elseif logbase == 10
    #     logfunction = 10
    # else
    #     logfunction = x --> log(logbase, x)
    # end

    x = 10 .^ range(log10(xmin), log10(xmax), num_points)
    # println(x)
    kD_list = unique(kD_list) # expecting it to be given unique anyways
    kD_full = repeat(kD_list, inner=length(x)) # repeat each kD for each dose
    x = repeat(x, outer=length(kD_list)) # repeat each x for each kD
   
    O1 = fw(x::Vector{Float64}, kD_full::Vector{Float64}, p_class, model::ModelClassicalKPLIFF; gradient_mode = false)
    p_list = Vector{Float64}(undef, length(kD_list))
    activation = Vector{Float64}(undef, length(kD_list))

    for (i,kD) in enumerate(kD_list)
        O1_kD = O1[kD_full.==kD]
        x_kD = x[kD_full.==kD]
        try
            p_list[i] = x_kD[findfirst(O1_kD .≥ potency_threshold)]
            activation[i] = O1_kD[findfirst(O1_kD .≥ potency_threshold)]
        catch
            p_list[i] = NaN
            activation[i] = O1_kD[end]

        end
    end

    thresholds = potency_threshold * ones(length(kD_list))

    return [kD_list p_list activation thresholds]
end



function represent_on_type(p_derepresented, model_by_type::Type{ModelClassicalKPLIFF})
    return ComponentArray(
        # fI=log(p_derepresented.fI),  # log
        alpha=log(p_derepresented.alpha),
        tT=log(p_derepresented.tT),
        g1=log(p_derepresented.g1),
        k_on_2d=log(p_derepresented.k_on_2d),
        kP=log(p_derepresented.kP),
        nKP=log(p_derepresented.nKP),
        phi=log(p_derepresented.phi),
        lambda=log(p_derepresented.lambda),
        delta=log(p_derepresented.delta),
        mu=log(p_derepresented.mu),
        yT=log(p_derepresented.yT),
        pT=log(p_derepresented.pT),
        p_up=log(p_derepresented.p_up),
        p_deg=log(p_derepresented.p_deg),
        y_up=log(p_derepresented.y_up),
        y_deg=log(p_derepresented.y_deg),
    
    
        # O2max=log(p_derepresented.O2max),
    )
    
    
end

function derepresent(p_repr, model::ModelClassicalKPLIFF)
    return ComponentArray(
        alpha=exp(p_repr.alpha),
        tT=exp(p_repr.tT),
        g1=exp(p_repr.g1),
        k_on_2d=exp(p_repr.k_on_2d),
       #  kD=exp(p_repr.kD),
        kP=exp(p_repr.kP),
        nKP=exp(p_repr.nKP),
        phi=exp(p_repr.phi),
        lambda=exp(p_repr.lambda), 
        delta=exp(p_repr.delta),
        mu=exp(p_repr.mu),
        yT=exp(p_repr.yT),
        pT=exp(p_repr.pT),
        p_up=exp(p_repr.p_up),
        p_deg=exp(p_repr.p_deg),
        y_up=exp(p_repr.y_up),
        y_deg=exp(p_repr.y_deg) 
    )
    
end