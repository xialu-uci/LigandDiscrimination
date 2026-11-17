struct ModelClassicalActivation <: AbstractClassicalModel
    p_classical_derepresented_ig::ComponentArray{Float64} # classical parameters
    p_derepresented_lowerbounds::ComponentArray{Float64} # lower bounds for derepresented parameters
    p_derepresented_upperbounds::ComponentArray{Float64} # upper bounds for derepresented parameters
    u0::Vector{Float64}  # Not used for algebraic model, but kept for compatibility for now...
    params_repr_ig::ComponentArray{Float64} # biophysical parameters mapped to spaces suitable for optimization # log, logit, sqrt transforms
    params_derepresented_ig::ComponentArray{Float64}
    
end

function make_ModelClassicalActivation(;)
   # close initial guess 
    p_classical_derepresented_ig = ComponentArray(
        # fI=0.5,
        alpha=1.9e6,
        tT=600,
        g1=0.8,
        k_on_2d=14.0, #(12,16)
        kP=0.5, #(0.3,0.7)
        nKP=2.0, #(1.5,2.5)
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
        p_classical=represent_on_type(p_classical_derepresented_ig, ModelClassicalActivation),
        # p_extra = represent_on_type(p_extra_derepresented_ig, ModelCombiClassic)
        # no flex
    )

    params_derepresented_ig = ComponentArray(
        p_classical=deepcopy(p_classical_derepresented_ig),
       # p_extra = deepcopy(p_extra_derepresented_ig)
        # no flex
        
    )
    
    


    return ModelClassicalActivation(
        p_classical_derepresented_ig,
        p_derepresented_lowerbounds,
        p_derepresented_upperbounds,
        u0,
        params_repr_ig,
        params_derepresented_ig,
        
    )
end

function fw(x::Vector{Float64}, kD::Vector{Float64}, p_class, model::ModelClassicalActivation)

   alpha, tT, g1, k_on_2d, kP, nKP, lambdaX, nC, XO1, O1max = p_class


   

    # eval_flex(x, p) = FlexiFunctions.evaluate_decompress(x, view(p, 1:length(p)))

    # for (xi, kDi) in zip(x, kD)
    #     CT = (1-fI)*(alpha * xi + tT + g1 * kDi / k_on_2d - sqrt((alpha * xi + tT + g1 * kDi / k_on_2d)^2 - 4 * alpha * xi * tT)) / 2
    #     CN = (1 / (1 + g1 * kDi / kP))^nKP * CT
    #     X = CN^nC / (lambdaX^nC + CN^nC)

    #     O1_val = X / (XO1 + X)
    #     O2_val = X # add back for o2 fitting

    #     O1i = O1max * O1_val 
    #     O2i = O2max * O2_val # add this back for o2 fitting
    #     # O2i = 0.0 # for o1 only

    #     push!(O1, O1i)
    #     push!(O2, O2i)
    # end
    CT = 0.5*(alpha * x .+ tT .+ (g1/k_on_2d *kD).- sqrt.((alpha * x .+ tT .+ (g1/k_on_2d *kD)).^2 .- 4 * alpha * tT * x ))

    CN = (1 ./(1 .+ g1/kP .* kD)).^nKP .* CT
    X = CN.^nC ./ (lambdaX^nC .+ CN.^nC)
    O1_unscaled = X ./ (XO1 .+ X) # set up like this in prep for flexi functions
    O1 = O1max .* O1_unscaled

    return O1
end



function represent_on_type(p_derepresented, model_by_type::Type{ModelClassicalActivation})
    return ComponentArray(
        # fI=log(p_derepresented.fI),  # log
        alpha=log(p_derepresented.alpha),
        tT=log(p_derepresented.tT),
        g1=log(p_derepresented.g1),
        k_on_2d=log(p_derepresented.k_on_2d),
        kP=log(p_derepresented.kP),
        nKP=sqrt(p_derepresented.nKP),
        lambdaX=log(p_derepresented.lambdaX),
        nC=sqrt(p_derepresented.nC),
        XO1=log(p_derepresented.XO1),
        O1max=log(p_derepresented.O1max),  # log
        # O2max=log(p_derepresented.O2max),
    )
    
    
end

function derepresent(p_repr, model::ModelClassicalActivation)
    return ComponentArray(
        alpha=exp(p_repr.alpha),
        tT=exp(p_repr.tT),
        g1=exp(p_repr.g1),
        k_on_2d=exp(p_repr.k_on_2d),
       #  kD=exp(p_repr.kD),
        kP=exp(p_repr.kP),
        nKP=(p_repr.nKP)^2,
        lambdaX=exp(p_repr.lambdaX),
        nC=(p_repr.nC)^2,
        XO1=exp(p_repr.XO1),
        O1max=exp(p_repr.O1max),  
    )
    
end