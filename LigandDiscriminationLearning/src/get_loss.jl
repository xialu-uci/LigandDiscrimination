function get_loss(params; learning_problem::LearningProblem{M}, gradient_mode = false, full = false) where {M<:AbstractModel}
   
    
    if !full
        data = learning_problem.data[learning_problem.mask, :]
    else
        data = learning_problem.data
    end
    # println(data)
    in1 = data[:,1] # x in rd, kD in p15
    # println("x: ", in1)
    in2 = data[:,2] # kD in rd, koff in p15
    # println("kD: ", in2)
    y = data[:,end]
    

    # println("y: $y")
    # println(size(y))
    # println("params $params")
    # println("is y_pred >1")
    
    params = derepresent_all(params, learning_problem.model) # will return input for AbstractFlexiBasicModel
    # println(params)
    y_pred = fw(in1, in2, params, learning_problem.model; gradient_mode = gradient_mode)
    # println(y_pred)
    # println("fw returns ", y_pred)
    # println(y_pred === nothing)
    # println(y_pred === nothing ? "nothing" : size(y_pred))
    # println(size(learning_problem.data[:,2:end]))

    if y_pred === nothing
        println("warn fw returned nothing")
        return 1e6 + sum(abs2, params)
    end

    y_pred_vec = vec(y_pred)
    y_vec = vec(y)

    if length(y_pred_vec) != length(y_vec)
        println("warn size mismatch")
        println("y_pred_vec = $(length(y_pred_vec)), y_vec = $(length(y_vec))")
        return 1e6 + sum(abs2, params)
    end
    # println("pred: $y_pred")
    # println(size(y_pred))
    # println(maximum(y_pred))

    ssr = sum(abs2, y - y_pred) # default p =2 (frobenius)
    # println("ssr: ", ssr)
    # make a map of what I need to backprop through for grad computation to figure out where to put the timer

    if learning_problem.loss_strategy == "vanilla"
        return ssr # = sum(abs2, y - y_pred) default p =2 (frobenius)
    elseif learning_problem.loss_strategy == "normalized"
        return ssr / length(y)
    elseif learning_problem.loss_strategy == "RMSE"
        return sqrt(ssr / length(y))
    end
    return ssr
end