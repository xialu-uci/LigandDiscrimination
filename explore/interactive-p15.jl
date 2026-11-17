using GLMakie
using Printf

# k_off = ratio * kD, as in the simulated data. Broadcasts over kD and/or k_p.
function p15_fn(kD, ratio, lambda, gamma, k_p, N, delta)
    k_off = ratio .* kD
    M = lambda .* (1 .+ k_off ./ k_p) .^ N
    return M .* (1 .- (delta ./ (M .- 1 / gamma)) .* kD)
end

# log10 of p, with NaN where p <= 0 or outside the z window (so nothing is drawn there)
function logz(p, zlims)
    map(p) do x
        x > 0 || return NaN32
        z = log10(x)
        (zlims[1] <= z <= zlims[2]) ? Float32(z) : NaN32
    end
end

function explore_p15_3d(; logkD_range = (-3, 3), logkP_range = (-1, 1),
                          zlims = (-6, 3), npts = 300,
                          n_kp_curves = 6, n_kd_curves = 6)

    logkD = collect(range(logkD_range..., length = npts))
    logkP = collect(range(logkP_range..., length = npts))
    kD = 10.0 .^ logkD
    kP = 10.0 .^ logkP

    # fixed values at which the "spread" curves are drawn
    logkP_fixed = collect(range(logkP_range..., length = n_kp_curves))
    logkD_fixed = collect(range(logkD_range..., length = n_kd_curves))

    fig = Figure(size = (1100, 900))
    ax = Axis3(fig[1, 1];
        xlabel = "kD", ylabel = "kP", zlabel = "p15",
        limits = (logkD_range, logkP_range, zlims),
        xticks = logkD_range[1]:logkD_range[2],
        yticks = logkP_range[1]:logkP_range[2],
        zticks = zlims[1]:zlims[2],
        xtickformat = vs -> ["1e$(round(Int, v))" for v in vs],
        ytickformat = vs -> ["1e$(round(Int, v))" for v in vs],
        ztickformat = vs -> ["1e$(round(Int, v))" for v in vs],
        azimuth = 1.2pi, elevation = pi/7,
    )

    specs = [
        ("lambda",         -4:0.02:0,   -3.0),
        ("gamma",          -6:0.02:-4,  -5.0),
        ("delta",          -7:0.02:-5,  -6.0),
        ("k_off/kD ratio", -3:0.05:3,    0.0),
    ]
    sg = SliderGrid(
        fig[2, 1],
        [(label = l, range = r, startvalue = s,
          format = x -> @sprintf("%.2e", 10.0^x)) for (l, r, s) in specs]...,
        (label = "N", range = 0:0.05:4, startvalue = 3.0,
         format = x -> @sprintf("%.2f", x)),
    )
    sl = sg.sliders
    lambda = lift(x -> 10.0^x, sl[1].value)
    gamma  = lift(x -> 10.0^x, sl[2].value)
    delta  = lift(x -> 10.0^x, sl[3].value)
    ratio  = lift(x -> 10.0^x, sl[4].value)
    N      = sl[5].value

    # p15 vs kD, one curve per fixed kP  (viridis colors)
    for (i, lkp) in enumerate(logkP_fixed)
        pts = lift(ratio, lambda, gamma, N, delta) do ratio, lambda, gamma, N, delta
            p = p15_fn(kD, ratio, lambda, gamma, 10.0^lkp, N, delta)
            Point3f.(logkD, Float32(lkp), logz(p, zlims))
        end
        frac = (i - 1) / max(n_kp_curves - 1, 1)
        lines!(ax, pts; color = frac, colorrange = (0, 1),
               colormap = :viridis, linewidth = 3)
    end

    # p15 vs kP, one curve per fixed kD  (plasma colors)
    for (j, lkd) in enumerate(logkD_fixed)
        pts = lift(ratio, lambda, gamma, N, delta) do ratio, lambda, gamma, N, delta
            p = p15_fn(10.0^lkd, ratio, lambda, gamma, kP, N, delta)
            Point3f.(Float32(lkd), logkP, logz(p, zlims))
        end
        frac = (j - 1) / max(n_kd_curves - 1, 1)
        lines!(ax, pts; color = frac, colorrange = (0, 1),
               colormap = :plasma, linewidth = 3)
    end

    Colorbar(fig[1, 2], colormap = :viridis, limits = logkP_range,
             label = "log10 kP  (curves along kD)")
    Colorbar(fig[1, 3], colormap = :plasma, limits = logkD_range,
             label = "log10 kD  (curves along kP)")

    return fig
end

fig = explore_p15_3d()
screen = display(fig)
isinteractive() || wait(screen)   # only block when run as a command-line script