using Optimization, OptimizationBBO


# takes and returns p_repr_ig (and only trains/computes loss using p_repr_ig.p_classical)
function bbo_learn(learning_problem, p_repr_ig)

    
    function obj_func(x, p)
        # UNTESTED: define reconstruct_learning_params_from_array to handle p_repr_ig structureFlexiSpace/FlexiBasicLearning/src/learning_protocols/diffevol.jl
        # UNTESTED: define LearningProblem in LigandDiscriminationLearning.jl to include model and data
        p_repr = reconstruct_learning_params_from_array(x, p_repr_ig,learning_problem.model) # this is where params are updated # the trick is the x is the actual params we want. 
        # only pass through p_repr_ig for the keys
        return get_loss(p_repr; learning_problem=learning_problem) # TODO: define get_loss 
    end
    # initial guess params array
    classical_params_array = collect(values(copy(p_repr_ig.p_classical)))

    # p
    p = [1.0, 100.0] # here p is just a placeholder, not used in the obj_func, but required by Optimization.jl
   
    # maxiters = 1 # j checking something
    maxiters = 300000 # not reduced for testing

    # callback is a function called at each iteration, s.t. optimzation stops if it returns true
    config = CallbackConfig() # just stores info for callback function in fields
    callback, loss_history, full_loss_history = create_bbo_callback_with_early_termination(
    config, maxiters, learning_problem, p_repr_ig) #UNTESTED: define create_bbo_callback_with_early_termination in LigandDiscriminationLearning.jl



    # create optimization problem # UNTESTED: define represent in LigandDiscriminationLearning.jl
    prob = Optimization.OptimizationProblem(
        obj_func,
        classical_params_array,
        p;
        lb= represent(learning_problem.model.p_derepresented_lowerbounds, learning_problem.model),
        ub= represent(learning_problem.model.p_derepresented_upperbounds, learning_problem.model))

    # solve optimization problem
    t0 = time()

    sol = solve(prob, OptimizationBBO.BBO_adaptive_de_rand_1_bin(); callback=callback, maxiters=maxiters)

    time_elapsed = time() - t0
    # is it converged
    println("success?", sol.retcode)
    fit_params_repr = reconstruct_learning_params_from_array(sol.u, p_repr_ig, learning_problem.model)
    # final_params_derepr = CombiCellModelLearning.derepresent_all(final_params_repr, intPoints, learning_problem.model)
    # UNTESTED: define derepresent_all in LigandDiscriminationLearning.jl
    result = (fit_params_repr = fit_params_repr, fit_params_derepr = derepresent_all(fit_params_repr, learning_problem.model), loss_history = loss_history, full_loss_history = full_loss_history, time = time_elapsed) # returns p_repr

    return result
end


