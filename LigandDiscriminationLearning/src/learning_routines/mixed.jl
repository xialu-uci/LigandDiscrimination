#TODO: make a mixed fitting routine that swaps between fitting classical w bbo and flexi w gradient descent (bfgs) for some number of epochs until convergence

# define an epoch as one round of fitting classical with bbo (for however many iterations) and flexi with gradient descent (bfgs) (for however many iterations).
# epoch convergence criteria = improvement criteria

# in between epochs mask = random_mask(n,k) to select a subset of data points to fit on 

# should return a result in the same format as other routines
    # tuple of (fit_params_repr, fit_params_derepr, loss_history, optimizer, time, gradient_history, parameter_history, flexi_mode_history, epoch_convergence_history)
    # new fields are 
        # flexi_mode_history = vector of 2-element vectors representing the optimization steps where flexi routine was used. (length = number of epochs)
            # e.g. ([20, 140], [170, 200], [250, 300]) means that the first epoch used flexi routine from iteration 20 to 140, the second epoch used flexi routine from iteration 170 to 200, and the third epoch used flexi routine from iteration 250 to 300
            # this also tells us the the first epoch used bbo routine from iteration 0 to 20, the second epoch used bbo routine from iteration 140 to 170, and the third epoch used bbo routine from iteration 200 to 250
        # epoch_convergence_history = float64 vector of between epoch improvements (length = number of epochs -1) 
            # e.g. [0.1, 0.01, 0.001] means that the first epoch improved the loss by 0.1, the second epoch improved the loss by 0.01, and the third epoch improved the loss by 0.001
            # this can be used to determine if the fitting has converged (e.g. if the last element is less than some threshold)



function mixed_classical_flexi_learn(learning_problem, p_repr_ig; classical_learn = bbo_learn, flexi_learn = gradient_descent_learn, max_epochs = 10, exit_condition = improvement_exit_condition, classical_config = (;), flexi_config = (;))
    flexi_results        = Vector{Any}(nothing, max_epochs)   # bfgs (a_result) per round
    classical_results = Vector{Any}(nothing, max_epochs)   # simplex (a_guess) per round
    epoch_convergence_history = Float64[]
    exit_condition_met = false
    n = size(learning_problem.data)[1]
    k = div(n,4) # use 1/4 of data points for each epoch
    
    # --- Rounds 1-n: simplex finds next a_guess, then bfgs finds flexi ---
    guess = p_repr_ig

    for i in 1:max_epochs
        println("Epoch $i...")
        new_mask = random_mask(n,k)
        println(length(new_mask))

        learning_problem.mask .= new_mask
        classical_result = classical_learn(learning_problem, guess; classical_config...) # FlexiBasicLearning.simplex_learn(my_prob, guess)
        classical_results[i] = classical_result
        
        
        flexi_results[i] = flexi_learn(learning_problem, classical_result.fit_params_repr; flexi_config...)
        
        guess = flexi_results[i].fit_params_repr

        imp = improvement(flexi_results)
        isnothing(imp) || push!(epoch_convergence_history, imp)
        println("Improvement after epoch $i: $imp")

    
        # here check for exit condition
        if !isnothing(exit_condition) # allows other exit criteria to be used
            if exit_condition(flexi_results)
                # escape exit with wiggle here.
                println("exit condition met at round $i")
                classical_results = classical_results[1:i]
                flexi_results = flexi_results[1:i]
                exit_condition_met = true
                break
            end
        end
        
    end

    return organize_mixed_results(learning_problem, flexi_results, classical_results, epoch_convergence_history, exit_condition_met)
end

function organize_mixed_results(learning_problem, flexi_results, classical_results, epoch_convergence_history, exit_condition_met)
    # organize results into a single result object

    # final fit params are the last flexi result
    fit_params_repr = flexi_results[end].fit_params_repr
    fit_params_derepr = derepresent_all(fit_params_repr, learning_problem.model)

    # concatenate loss histories from classical and flexi results, alternating between them
    loss_history = Float64[]
    full_loss_history = Float64[]
    flexi_mode_history = Vector{Tuple{Int, Int}}() # also get flexi_mode_history here
    for i in eachindex(flexi_results)
        append!(loss_history, classical_results[i].loss_history)
        append!(full_loss_history, classical_results[i].full_loss_history)
        flexi_start = length(loss_history) + 1
        append!(loss_history, flexi_results[i].loss_history)
        append!(full_loss_history, flexi_results[i].full_loss_history)
        flexi_end = length(loss_history)
        push!(flexi_mode_history, (flexi_start, flexi_end))
    end

    time = sum([r.time for r in classical_results]) + sum([r.time for r in flexi_results])
    # concatenate gradient and parameter histories from flexi results w vcat
    gradient_history = vcat([r.gradient_history for r in flexi_results]...)
    parameter_history = vcat([r.parameter_history for r in flexi_results]...)

    result = (fit_params_repr = fit_params_repr, fit_params_derepr = fit_params_derepr, loss_history = loss_history, full_loss_history = full_loss_history, time = time,
        gradient_history = gradient_history, parameter_history = parameter_history,
        flexi_mode_history = flexi_mode_history,  epoch_convergence_history = epoch_convergence_history, exit_condition_met = exit_condition_met)

    return result
end

function improvement_exit_condition(results; threshold = 1e-6)
    #println(results)
    i = findlast(!isnothing, results)
    imp = improvement(results)
    if !isnothing(imp)
        println("exit check improvement:", imp)
    end
    return i > 1 && abs(imp) < threshold # improvement should be negative (loss decreases)
end

function improvement(results)
    i = findlast(!isnothing, results)
    if i>1
        return results[i].full_loss_history[end] - results[i-1].full_loss_history[end]
    else
        return nothing
    end
end

function random_mask(n, k)
    mask = zeros(Bool, n)
    mask[randperm(n)[1:k]] .= true
    return mask
end