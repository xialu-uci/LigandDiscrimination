using GLMakie
using Printf

# k_off = ratio * kD, as in the simulated data. Broadcasts over kD and/or k_p.
function pettman_p15_fn(kD, kP, q)
    (; lambda, gamma, N, delta, ratio) = q
    k_off = ratio * kD                       # k_off scales with kD, as in your simulated data
    M = lambda * (1 + k_off / kP)^N
    return M * (1 - delta / (M - 1 / gamma) * kD)
end

pettman_specs = [
    (:lambda, -4:0.02:0,  -3.0, :log),
    (:gamma,  -6:0.02:-4, -5.0, :log),
    (:delta,  -7:0.02:-5, -6.0, :log),
    (:ratio,  -3:0.05:3,   0.0, :log),
    (:N,       0:0.05:4,   3.0, :lin),
]


# log10 of p, with NaN where p <= 0 or outside the z window (so nothing is drawn there)
function logz(p, zlims)
    map(p) do x
        x > 0 || return NaN32
        z = log10(x)
        (zlims[1] <= z <= zlims[2]) ? Float32(z) : NaN32
    end
end

# get p15 from dose response curves

# ---------- dose-response model (scalar version of your fw) ----------
# response(x, kD, kP, q) -> O1. Swap this out for future model variants.
function O1_classical_activation(x, kD, kP, q)
    (; alpha, tT, g1, k_on_2d, nKP, lambdaX, nC, XO1, O1max) = q

    S  = alpha * x + tT + g1 / k_on_2d * kD
    CT = 0.5 * (S - sqrt(max(S^2 - 4 * alpha * tT * x, 0.0)))   # max() guards round-off
    CN = (1 / (1 + g1 / kP * kD))^nKP * CT
    X  = CN^nC / (lambdaX^nC + CN^nC)
    return O1max * X / (XO1 + X)
end

# classical activation specs

classical_activation_specs = [
    (:alpha,   0:0.02:9,       log10(1.9e6), :log),   # 1 to 1e9
    (:tT,      -5:0.02:3,      log10(600),   :log),   # 1e-5 to 1e3
    (:g1,      -5:0.02:2,      log10(0.8),   :log),   # 1e-5 to 100
    (:k_on_2d, -5:0.02:2,      log10(14.0),  :log),   # 1e-5 to 100
    (:nKP,     0.0:0.01:4.0,   2.0,          :lin),   # 1e-3 to 4
    (:lambdaX, -5:0.02:3,      log10(0.08),  :log),   # 1e-5 to 1e3
    (:nC,      0.05:0.05:5.0,  2.0,          :lin),   # 0.01 to 5
    (:XO1,     -2:0.02:0,      log10(0.5),   :log),   # 0.01 to 1
    (:O1max,   0.1:0.01:1.0,   0.8,          :lin),   # 0.1 to 1
    (:thr,     0.01:0.01:0.9,  0.15,         :lin),   # potency threshold (must stay below O1max)
]

function kpliff_response(x, kD, kP, q)
    (; alpha, tT, g1, k_on_2d, phi, lambda, delta, mu, yT, p_up, p_deg, y_up, y_deg) = q

    k_ratio = g1 / k_on_2d * kD
    k_off = g1 * kD

    CT = 0.5 * (alpha * x + tT + k_ratio - sqrt((alpha * x + tT + k_ratio)^2 - 4 * alpha * tT * x))
    CN = (1 / (phi + k_off / kP)) * (k_off / (k_off + kP)) * CT
    Y = yT * (y_up + lambda * CN) / (y_up + lambda * CN + y_deg)
    P = (p_up + delta * Y) / (p_up + delta * Y + p_deg + mu * CN)

    # k_ratio = g1 / k_on_2d .* kD
    # k_off = g1 .* kD

    # CT = 0.5*(alpha * x .+ tT .+ (k_ratio).- sqrt.((alpha * x .+ tT .+ (k_ratio)).^2 .- 4 * alpha * tT * x ))
    
    # CN = (1 ./(phi .+ k_off ./ kP)) .* (k_off)./(k_off .+ kP) .* CT 
   
    # Y = yT * (y_up .+ lambda * CN) ./ (y_up .+ lambda * CN .+ y_deg)
    # P = (p_up .+ delta * Y) ./ (p_up .+ delta * Y .+ p_deg .+ mu * CN)

    return P
end

kpliff_specs = [
    (:alpha,   0:0.02:9,       log10(1.9e6), :log),   # 1 to 1e9
    (:tT,      -5:0.02:3,      log10(600),   :log),   # 1e-5 to 1e3
    (:g1,      -5:0.02:2,      log10(0.8),   :log),   # 1e-5 to 100
    (:k_on_2d, -5:0.02:2,      log10(14.0),  :log),   # 1e-5 to 100
    # (:kP,      -3:0.01:3,      log10(0.5),          :log),
    (:phi,     -3:0.01:3,      log10(0.5),   :log),
    (:lambda,  -5:0.02:3,      log10(0.08),  :log),
    (:delta,   -5:0.02:3,      log10(0.1),  :log),
    (:mu,      -3:0.02:2,     log10(0.5),  :log),
    (:yT,       2:0.02:4,      log10(300),    :log),
    (:p_up,    -4:0.02:2,     log10(0.5),  :log),
    (:p_deg,   -4:0.02:2,     log10(0.5),  :log),
    (:y_up,    -4:0.02:2,     log10(0.5),  :log),
    (:y_deg,   -4:0.02:2,     log10(0.5),  :log),
    (:thr,    0.01:0.01:0.9,  0.15,         :lin),   # potency threshold (must stay below O1max)
]



# ---------- build a potency function from any response function ----------
# Scans a log-spaced dose grid and returns the first dose with response >= thr (NaN if none),
# the same logic as get_potency. interp = true refines the answer by linear interpolation
# in log10(dose) between the two bracketing grid points.
function make_grid_potency(response; xmin = 1e-8, xmax = 1e-1, ngrid = 500, interp = false)
    xs = 10.0 .^ range(log10(xmin), log10(xmax), length = ngrid)
    return function (kD, kP, q)
        prev_y = NaN
        for i in eachindex(xs)
            y = response(xs[i], kD, kP, q)
            if y >= q.thr
                if interp && i > 1 && isfinite(prev_y) && y > prev_y
                    f = (q.thr - prev_y) / (y - prev_y)
                    return 10.0^((1 - f) * log10(xs[i-1]) + f * log10(xs[i]))
                end
                return xs[i]
            end
            prev_y = y
        end
        return NaN
    end
end

function explore_3d(potency_func, specs;
                    logkD_range = (-3, 3), logkP_range = (-1, 1), zlims = (-8, -1),
                    npts = 200, n_kp_curves = 6, n_kd_curves = 6)

    logkD = collect(range(logkD_range..., length = npts))
    logkP = collect(range(logkP_range..., length = npts))
    kD = 10.0 .^ logkD
    kP = 10.0 .^ logkP
    logkP_fixed = collect(range(logkP_range..., length = n_kp_curves))
    logkD_fixed = collect(range(logkD_range..., length = n_kd_curves))

    fig = Figure(size = (1100, 950))
    ax = Axis3(fig[1, 1];
        xlabel = "kD", ylabel = "kP", zlabel = "p15",
        limits = (logkD_range, logkP_range, zlims),
        xticks = logkD_range[1]:logkD_range[2],
        yticks = logkP_range[1]:logkP_range[2],
        zticks = zlims[1]:zlims[2],
        xtickformat = vs -> ["1e$(round(Int, v))" for v in vs],
        ytickformat = vs -> ["1e$(round(Int, v))" for v in vs],
        ztickformat = vs -> ["1e$(round(Int, v))" for v in vs],
        azimuth = 1.2pi, elevation = pi / 7,
    )

    sg = SliderGrid(fig[2, 1:3],
        [(label = String(n), range = r, startvalue = s,
          format = n_scale == :log ? (x -> @sprintf("%.2e", 10.0^x))
                                   : (x -> @sprintf("%.3g", x)))
         for (n, r, s, n_scale) in specs]...)

    names = Tuple(s[1] for s in specs)
    scales = [s[4] for s in specs]
    # NamedTuple of actual parameter values, updated whenever any slider moves
    q = lift([sl.value for sl in sg.sliders]...) do vals...
        NamedTuple{names}(Tuple(scales[i] == :log ? 10.0^vals[i] : Float64(vals[i])
                                for i in eachindex(vals)))
    end

    # p15 vs kD, one curve per fixed kP
    for (i, lkp) in enumerate(logkP_fixed)
        pts = lift(q) do q
            Point3f.(logkD, Float32(lkp), logz(potency_func.(kD, 10.0^lkp, Ref(q)), zlims))
        end
        lines!(ax, pts; color = (i - 1) / max(n_kp_curves - 1, 1),
               colorrange = (0, 1), colormap = :viridis, linewidth = 3)
    end

    # p15 vs kP, one curve per fixed kD
    for (j, lkd) in enumerate(logkD_fixed)
        pts = lift(q) do q
            Point3f.(Float32(lkd), logkP, logz(potency_func.(10.0^lkd, kP, Ref(q)), zlims))
        end
        lines!(ax, pts; color = (j - 1) / max(n_kd_curves - 1, 1),
               colorrange = (0, 1), colormap = :plasma, linewidth = 3)
    end

    Colorbar(fig[1, 2], colormap = :viridis, limits = logkP_range,
             label = "log10 kP  (curves along kD)")
    Colorbar(fig[1, 3], colormap = :plasma, limits = logkD_range,
             label = "log10 kD  (curves along kP)")
    return fig
end

fig1 = explore_3d(pettman_p15_fn, pettman_specs; zlims = (-6, 3))

p15_classical_activation = make_grid_potency(O1_classical_activation; xmin = 1e-8, xmax = 1e-1)

fig2 = explore_3d(p15_classical_activation, classical_activation_specs;
                  logkP_range = (-1, log10(2.0)),
                  zlims = (-8, -1))

p15_kpliff = make_grid_potency(kpliff_response; xmin = 1e-8, xmax = 1e-1)
fig3 = explore_3d(p15_kpliff, kpliff_specs;
                  logkP_range = (-1, log10(2.0)),
                  zlims = (-8, -1))

screen1 = display(GLMakie.Screen(), fig1)
screen2 = display(GLMakie.Screen(), fig2)
screen3 = display(GLMakie.Screen(), fig3)

# keep the script alive until both windows are closed (only matters when run as a script)
if !isinteractive()
    wait(screen1)
    wait(screen2)
end