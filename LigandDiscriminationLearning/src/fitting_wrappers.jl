
#fit one dataset with one model, i.e. fit model to rd data from a single t cell condition 
function fit(data, model_constructor, learning_routine; loss_strategy = "vanilla", save_path = nothing)
# make model
model = model_constructor()# LigandDiscriminationLearning.make_ModelClassicalActivation()

ig = model.params_repr_ig

mask = Vector{Bool}(trues(size(data)[1])) # future: can add argument to construct masks

# make r-d LearningProblem
my_prob = LigandDiscriminationLearning.LearningProblem(
    data = data,
    model = model,
    mask = mask,
    loss_strategy = loss_strategy
)

# test bbo_learn
result = learning_routine(my_prob, ig)# LigandDiscriminationLearning.bbo_learn(my_prob, ig)

if !isnothing(save_path)
     mkpath(dirname(save_path))
    @save save_path result my_prob
end

return result, my_prob

end
