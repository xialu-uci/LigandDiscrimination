struct ModelClassicalLimited <: AbstractClassicalModel
    p_classical_derepresented_ig::ComponentArray{Float64} # classical parameters
    p_derepresented_lowerbounds::ComponentArray{Float64} # lower bounds for derepresented parameters
    p_derepresented_upperbounds::ComponentArray{Float64} # upper bounds for derepresented parameters
    u0::Vector{Float64}  # Not used for algebraic model, but kept for compatibility for now...
    params_repr_ig::ComponentArray{Float64} # biophysical parameters mapped to spaces suitable for optimization # log, logit, sqrt transforms
    params_derepresented_ig::ComponentArray{Float64}
    
end

function make_ModelClassicalLimited(;)
   # close initial guess 
    p_classical_derepresented_ig = ComponentArray(
        # fI=0.5,
        alpha=1.9e6,
        tT=600,
        g1=0.8,
        k_on_2d=14.0, #(12,16)
        kP=0.5, #(0.3,0.7)
        nKP=2.0, #(1.5,2.5)
        phi = 0.5, # phi is the rate that C_N becomes nonsignaling complex C_N-
        lambdaX=0.08, #(0.03,0.1)
        nC=2.0, #(1.5,2.5)
        XO1=0.5, #(0.3,0.7)
        O1max=0.8, #(0.7,1.0)
        
    )


    # tight bounds around true params

    p_derepresented_lowerbounds = ComponentArray(
        # fI=1e-5, # don't let this be zero 
        alpha=1.0,
        tT=1e-5,
        g1=1e-5,
        k_on_2d=1e-5,
        kP=0.1,
        nKP=1e-3,
        phi = 0.1,
        lambdaX=1e-5,
        nC=0.01 ,
        XO1=0.01,
        O1max=0.1,
        # O2max=10.0,
        # O2max=0.0
        # extraCD2 = 0.5, # have to change how handling this later
        # extraPD1 = 20.0
    )

   


    p_derepresented_upperbounds = ComponentArray(
        # fI= 1.0,
        alpha=1e9,
        tT=1000.0,
        g1=100.0,
        k_on_2d=100.0,
        kP=2.0,
        nKP=4.0,
        phi = 2.0,
        lambdaX=1000.0,
        nC=5.0,
        XO1=1.0,
        O1max=1.0,
        # O2max=200.0,
        # O2max=0.0
        # extraCD2 = 1.0; # have to change how handling later
        # extraPD1 = 200.0
    )

    
    u0 = [0.0]

    params_repr_ig = ComponentArray(
        p_classical=represent_on_type(p_classical_derepresented_ig, ModelClassicalLimited),
        # p_extra = represent_on_type(p_extra_derepresented_ig, ModelCombiClassic)
        # no flex
    )

    params_derepresented_ig = ComponentArray(
        p_classical=deepcopy(p_classical_derepresented_ig),
       # p_extra = deepcopy(p_extra_derepresented_ig)
        # no flex
        
    )
    
    


    return ModelClassicalLimited(
        p_classical_derepresented_ig,
        p_derepresented_lowerbounds,
        p_derepresented_upperbounds,
        u0,
        params_repr_ig,
        params_derepresented_ig,
        
    )
end

function fw(x::Vector{Float64}, kD::Vector{Float64}, p_class, model::ModelClassicalLimited; gradient_mode = false)


    alpha, tT, g1, k_on_2d, kP, nKP, phi, lambdaX, nC, XO1, O1max = p_class

    CT = 0.5*(alpha * x .+ tT .+ (g1/k_on_2d *kD).- sqrt.((alpha * x .+ tT .+ (g1/k_on_2d *kD)).^2 .- 4 * alpha * tT * x ))
    # println("CT: $(length(CT))")

    CN =  (1 ./(1 .+ g1/kP .* kD)).^nKP .* (g1 .* kD)./(g1 .* kD .+ phi) .* CT
    # println("CN: $(length(CN))")

    X = CN.^nC ./ (lambdaX^nC .+ CN.^nC)
    O1_unscaled = X ./ (XO1 .+ X) # set up like this in prep for flexi functions
    O1 = O1max .* O1_unscaled

    # println(length(O1))

    return O1
end

function get_potency(kD_list::Vector{Float64}, p_class, model::ModelClassicalLimited; potency_threshold = .15, xmin = 1e-8, xmax = 1e-1, num_points = 1000)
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
   
    O1 = fw(x::Vector{Float64}, kD_full::Vector{Float64}, p_class, model::ModelClassicalLimited; gradient_mode = false)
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



function represent_on_type(p_derepresented, model_by_type::Type{ModelClassicalLimited})
    return ComponentArray(
        # fI=log(p_derepresented.fI),  # log
        alpha=log(p_derepresented.alpha),
        tT=log(p_derepresented.tT),
        g1=log(p_derepresented.g1),
        k_on_2d=log(p_derepresented.k_on_2d),
        kP=log(p_derepresented.kP),
        nKP=sqrt(p_derepresented.nKP),
        phi=log(p_derepresented.phi),
        lambdaX=log(p_derepresented.lambdaX),
        nC=sqrt(p_derepresented.nC),
        XO1=log(p_derepresented.XO1),
        O1max=log(p_derepresented.O1max),  # log
        # O2max=log(p_derepresented.O2max),
    )
    
    
end

function derepresent(p_repr, model::ModelClassicalLimited)
    return ComponentArray(
        alpha=exp(p_repr.alpha),
        tT=exp(p_repr.tT),
        g1=exp(p_repr.g1),
        k_on_2d=exp(p_repr.k_on_2d),
       #  kD=exp(p_repr.kD),
        kP=exp(p_repr.kP),
        nKP=(p_repr.nKP)^2,
        phi=exp(p_repr.phi),
        lambdaX=exp(p_repr.lambdaX),
        nC=(p_repr.nC)^2,
        XO1=exp(p_repr.XO1),
        O1max=exp(p_repr.O1max),  
    )
    
end