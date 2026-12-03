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
        # epoch_convergence_history = binary vector of whether each epoch converged or not (true if converged, false if not) (length = number of epochs)