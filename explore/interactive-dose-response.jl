using GLMakie
using Printf




# get p15 from dose response curves

# ---------- dose-response model (scalar version of your fw) ----------
# response(x, kD, kP, q) -> O1. Swap this out for future model variants.
function O1_classical_activation(x, kD, q)
    (; alpha, tT, g1, k_on_2d, kP, nKP, lambdaX, nC, XO1, O1max) = q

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
    (:kP,      -3:0.01:3,      0.0,          :log),
    (:nKP,     0.0:0.01:4.0,   2.0,          :lin),   # 1e-3 to 4
    (:lambdaX, -5:0.02:3,      log10(0.08),  :log),   # 1e-5 to 1e3
    (:nC,      0.05:0.05:5.0,  2.0,          :lin),   # 0.01 to 5
    (:XO1,     -2:0.02:0,      log10(0.5),   :log),   # 0.01 to 1
    (:O1max,   0.1:0.01:1.0,   0.8,          :lin),   # 0.1 to 1
    (:thr,     0.01:0.01:0.9,  0.15,         :lin),   # potency threshold (must stay below O1max)
]

# kpliff func and specs

function kpliff_response(x, kD, q)
    (; alpha, tT, g1, k_on_2d, kP, phi, lambda, delta, mu, yT, p_up, p_deg, y_up, y_deg) = q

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
    (:kP,      -3:0.01:3,      log10(0.5),          :log),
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



# ---------- dose-response explorer: activation vs [pMHC] (x) and kD ----------
# response(x, kD, kP, q) -> O1. kP is held fixed by an extra slider.
function explore_dose_response(response, specs;
                               logx_range = (-8, 0), logkD_range = (-3, 3),
                               
                               zlims = (0, 1), npts_x = 150, npts_kD = 100,
                               n_kd_curves = 7)

    logx  = collect(range(logx_range...,  length = npts_x))
    logkD = collect(range(logkD_range..., length = npts_kD))
    xs, kDs = 10.0 .^ logx, 10.0 .^ logkD
    logkD_fixed = collect(range(logkD_range..., length = n_kd_curves))

    fig = Figure(size = (1100, 1000))
    ax = Axis3(fig[1, 1];
        xlabel = "[pMHC]", ylabel = "kD", zlabel = "activation",
        limits = (logx_range, logkD_range, zlims),
        xticks = logx_range[1]:logx_range[2],
        yticks = logkD_range[1]:logkD_range[2],
        xtickformat = vs -> ["1e$(round(Int, v))" for v in vs],
        ytickformat = vs -> ["1e$(round(Int, v))" for v in vs],
        azimuth = 1.3pi, elevation = pi / 6,
    )

    # model sliders plus one extra slider for (kP included)
    all_specs = vcat(collect(specs))
    sg = SliderGrid(fig[2, 1:2],
        [(label = String(n), range = r, startvalue = s,
          format = sc == :log ? (x -> @sprintf("%.2e", 10.0^x)) : (x -> @sprintf("%.3g", x)))
         for (n, r, s, sc) in all_specs]...)

    nspec  = length(specs)
    names  = Tuple(s[1] for s in specs)
    scales = [s[4] for s in specs]
    q = lift([sl.value for sl in sg.sliders[1:nspec]]...) do vals...
        NamedTuple{names}(Tuple(scales[i] == :log ? 10.0^vals[i] : Float64(vals[i])
                                for i in eachindex(vals)))
    end
    # kP = lift(v -> 10.0^v, sg.sliders[end].value) # should be included in specs now

    # activation surface over (log x, log kD)
    Z = lift(q) do q
        Float32[response(x, kd, q) for x in xs, kd in kDs]
    end
    surface!(ax, logx, logkD, Z; colormap = :viridis, colorrange = zlims,
             shading = NoShading, alpha = 0.85, transparency = true)

    # dose-response curves (activation vs x) at fixed kD, drawn on the surface
    for (j, lkd) in enumerate(logkD_fixed)
        pts = lift(q) do q
            Point3f.(logx, Float32(lkd), Float32[response(x, 10.0^lkd, q) for x in xs])
        end
        lines!(ax, pts; color = (j - 1) / max(n_kd_curves - 1, 1),
               colorrange = (0, 1), colormap = :plasma, linewidth = 3)
    end

    # potency threshold plane at activation = thr (where p15 is read off)
    thr_plane = lift(q) do q
        fill(Float32(q.thr), 2, 2)
    end

    surface!(ax, collect(logx_range), collect(logkD_range), thr_plane;
             color = fill(RGBAf(1, 0, 0, 0.25), 2, 2), shading = NoShading,
             transparency = true)

    Colorbar(fig[1, 2], colormap = :viridis, limits = zlims, label = "activation")
    Colorbar(fig[1, 3], colormap = :plasma, limits = logkD_range,
             label = "log10 kD  (dose-response curves)")
    return fig
end

fig1 = explore_dose_response(O1_classical_activation, classical_activation_specs)
fig2 = explore_dose_response(kpliff_response, kpliff_specs;
                             logx_range = (-8, -1), logkD_range = (-3, 3),
                             zlims = (0, 1), npts_x = 150, npts_kD = 100,
                             n_kd_curves = 7)

#fig1 = explore_3d(pettman_p15_fn, pettman_specs; zlims = (-6, 3))

#p15_classical_activation = make_grid_potency(O1_classical_activation; xmin = 1e-8, xmax = 1e-1)

#fig2 = explore_3d(p15_classical_activation, classical_activation_specs;
                #   logkP_range = (-1, log10(2.0)),
                #   zlims = (-8, -1))

screen1 = display(GLMakie.Screen(), fig1)
screen2 = display(GLMakie.Screen(), fig2)

# keep the script alive until both windows are closed (only matters when run as a script)
if !isinteractive()
    wait(screen1)
    wait(screen2)
end