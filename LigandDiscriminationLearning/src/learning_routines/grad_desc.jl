using Optimization
using OptimizationOptimJL
using OptimizationOptimisers
using SciMLSensitivity
using LineSearches
using Zygote
# using FlexiBasicLearning
using ForwardDiff



# using Forward Diff instead of Zygote because no ODE solver.
function gradient_descent_learn(learning_problem, ig; 
    optimizer = :bfgs, 
    learning_rate=0.01, # for adam
    linesearch=nothing, # for gd or bfgs
    maxiters=10000, 
    print_frequency = 1000, 
    save_parameters = true, 
)

    # timing
    t0 = Base.time()

    p_classical_fixed = copy(ig.p_classical)   # outside, once

    function flexi_loss(flex1_params, p)
        # TODO: make this compatible with the unmixed models too
        params = ComponentArray(
            p_classical = p_classical_fixed,
            flex1_params = flex1_params
        )
        # println("params in flexi_loss = $params")
        loss = get_loss(params; learning_problem=learning_problem, gradient_mode=true)
    
       return loss
    end

    config = CallbackConfig(;print_frequency = print_frequency, save_parameters = save_parameters)



    loss_history = Float64[]
    full_loss_history = Float64[] # full data
    best_loss = Ref(Inf)
    best_params = Ref{Any}(nothing)
    # opt_swap = false # flag to indicate if we have swapped to backup optimizer
    # back_up_used = false
    # # grad_norm_history = Float64[]
    

    parameter_history = config.save_parameters ? [] : nothing
    gradient_history = config.save_parameters ? [] : nothing
    
    function callback(p, lossval)
        push!(loss_history, lossval)
        full_loss = get_loss(ComponentArray(p_classical = p_classical_fixed, flex1_params = p.u); learning_problem=learning_problem, gradient_mode=false, full=true)
        push!(full_loss_history, full_loss)
        current_iter = length(loss_history)
        
        if lossval < best_loss[]
            best_loss[] = lossval
            best_params[] = copy(p.u)
        end

        if config.save_parameters
            # if current_iter % config.print_frequency == 0
            push!(gradient_history, copy(p.grad))
            push!(parameter_history, copy(p.u))
                # push!(save_its, )
            # end   
        end

        


        if config.verbose && current_iter % config.print_frequency == 0 
            qdrms = sqrt(lossval / config.constants.qdrms_divisor)
            println("In grad_descent, iteration $current_iter: loss=$lossval, qdrms=$qdrms at $(now())")
            flush(stdout)
        end

        # early stopping: if within sqrt(eps()) of the minimum loss, stop early (this is consistent with hager zhang 2006)
        if lossval < config.min_loss + sqrt(eps())
            println("Early stopping: loss $lossval is within sqrt(eps()) of the minimum loss $(config.min_loss) at iteration $current_iter")
            return true
        end
        return false 
    end



    optf = Optimization.OptimizationFunction(flexi_loss, Optimization.AutoForwardDiff())
    

    flexi_ig = collect(ig.flex1_params) 

    prob = Optimization.OptimizationProblem(optf, flexi_ig) 

    opt_alg = build_optimizer(optimizer; learning_rate=learning_rate, linesearch=linesearch)

    
    sol = solve(prob, opt_alg; callback=callback, maxiters=maxiters)
    
    
    println("Final loss: $(sol.objective)")
    println("Best loss found during optimization: $(best_loss[])")
    
  
    time = Base.time() - t0
    println("Gradient descent ($optimizer) time: $time")

    fit_params_repr = ComponentArray(
        p_classical = ig.p_classical,
        flex1_params = best_params[]
    ) # TODO: make this compatible with unmixed models too

    #TODO: add full_parameter_history which stores full ComponenetArray of p_classical and flex1_params
    # p_classical does not change within a single gd so just add p_classical to the history of flex1_params
    full_parameter_history = config.save_parameters ? [ComponentArray(p_classical = ig.p_classical, flex1_params = p) for p in parameter_history] : nothing
    result = (fit_params_repr = fit_params_repr, fit_params_derepr = derepresent_all(fit_params_repr, learning_problem.model),
     loss_history = loss_history, full_loss_history = full_loss_history, optimizer = optimizer, time = time,
            gradient_history = config.save_parameters ? gradient_history : nothing,
            parameter_history = config.save_parameters ? full_parameter_history : nothing,
           )

    # fit_params_derepr = FlexiBasicLearning.derepresent_all(fit_params_repr, learning_problem.model)

    return result # returns p_repr.flex1_params

    
end

# helper builds optimizer
function build_optimizer(name::Symbol; learning_rate=0.01, linesearch=nothing)
    if name == :gradient_descent
        return linesearch === nothing ?
            OptimizationOptimJL.GradientDescent() :
            OptimizationOptimJL.GradientDescent(linesearch=linesearch)
    elseif name == :bfgs
        return linesearch === nothing ?
            OptimizationOptimJL.BFGS() :
            OptimizationOptimJL.BFGS(linesearch=linesearch)
    elseif name == :adam
        return OptimizationOptimisers.Adam(learning_rate)
    else
        error("Unknown optimizer :$name. Supported: :gradient_descent, :bfgs, :adam")
    end
end
