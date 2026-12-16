using Pkg
Pkg.activate("notebooks")

using CSV
using DataFrames
using Statistics
using Printf
using Random
using Plots
using StatsPlots

gr()

# Set a standard font family so text stays editable in Illustrator after SVG export.
const FONT_FAMILY = "Helvetica"
default(;
    fontfamily=FONT_FAMILY,
    titlefontfamily=FONT_FAMILY,
    guidefontfamily=FONT_FAMILY,
    tickfontfamily=FONT_FAMILY,
    legendfontfamily=FONT_FAMILY,
    framestyle=:box,
)

"savefig both .png and .svg alongside each other."
function savefig_both(p, stem::AbstractString)
    savefig(p, stem * ".png")
    savefig(p, stem * ".svg")
end

results_dir = joinpath("results")
summary_dir = joinpath(results_dir, "bic_summary.csv")
df = CSV.read(summary_dir, DataFrame)

# Fixed plotting order for the tied configurations (must match fit script).
const CONFIG_ORDER = ["full", "τ", "a₀", "τ_a₀", "v", "B"]
const CONFIG_RANK = Dict(c => i for (i, c) in enumerate(CONFIG_ORDER))

# Runs that NaN-ed out are absent or non-finite; drop them.
df = df[in.(df.tied, Ref(CONFIG_ORDER)), :]
df = df[isfinite.(df.bic), :]

df.tied_rank = [CONFIG_RANK[t] for t in df.tied]

# Sort rats by total trial count so the heatmap y-axis has an interpretable order.
rat_order = sort(unique(df[:, [:rat, :n_trials]]), :n_trials).rat

# ΔBIC relative to the best (lowest) BIC for each rat.
transform!(groupby(df, :rat), :bic => (b -> b .- minimum(b)) => :ΔBIC)

# ΔBIC relative to the full model (NaN if the rat has no full entry).
transform!(groupby(df, :rat)) do sub
    full_rows = sub[sub.tied .== "full", :]
    sub.ΔBIC_from_full = isempty(full_rows) ?
        fill(NaN, nrow(sub)) :
        sub.bic .- full_rows.bic[1]
    sub
end

# Flag the winning (ΔBIC == 0) configuration for each rat.
df.is_best = df.ΔBIC .== 0

# Plot 1: ΔBIC heatmap (rat × config), relative to full model
M = Matrix{Float64}(undef, length(rat_order), length(CONFIG_ORDER))
for (i, rat) in enumerate(rat_order)
    for (j, cfg) in enumerate(CONFIG_ORDER)
        row = df[(df.rat .== rat) .& (df.tied .== cfg), :]
        M[i, j] = isempty(row) ? NaN : row.ΔBIC_from_full[1]
    end
end

# Symmetric color range around 0 so improvements/worsenings are visually balanced.
finite_vals = M[isfinite.(M)]
absmax_val  = isempty(finite_vals) ? 1.0 : maximum(abs.(finite_vals))

# Blues on a fixed 0-15000 scale: darker = larger BIC increase over full.
p_heat = heatmap(
    CONFIG_ORDER,
    rat_order,
    M;
    xlabel="Tied DDM parameters",
    ylabel="Rat (sorted by # trials, ascending)",
    title="ΔBIC relative to full model per rat",
    color=:Blues,
    colorbar_title="ΔBIC from full",
    clims=(0, 15000),
    grid=false,
    size=(820, 620),
    left_margin=10Plots.mm,
    bottom_margin=8Plots.mm,
)

# Mark the best (lowest-BIC) config per rat — skip rats with no finite entries.
for (i, rat) in enumerate(rat_order)
    row = M[i, :]
    valid_idx = findall(isfinite, row)
    isempty(valid_idx) && continue
    j = valid_idx[argmin(row[valid_idx])]
    scatter!(
        p_heat,
        [CONFIG_ORDER[j]], [rat];
        marker=:star5,
        markersize=10,
        color=:gold,
        markerstrokecolor=:black,
        markerstrokewidth=1.2,
        label="",
    )
end

savefig_both(p_heat, joinpath(results_dir, "bic_heatmap_from_full"))

# Plot 2: ΔBIC from full by config, one dot per rat (n varies where a fit NaN-ed out).
# Written as SVG in the coordinates of panel B in BIC_Comparison.svg (pt, same
# artboard, no background), so it pastes in place in Illustrator.
const ARTBOARD = (584.38, 232.3)
const X0, X1, Y0, Y1 = 340.19, 583.88, 201.8, 34.08   # axes: left, right, bottom, top
const X_CONFIG = [366.07, 404.45, 442.84, 481.23, 519.61, 558.0]
const BOX_W, CAP_W, DOT_R, JITTER = 24.95, 12.0, 1.3, 14.0

ΔBIC_by_config = [filter(isfinite, df[df.tied .== c, :ΔBIC_from_full]) for c in CONFIG_ORDER]
y_top = 1.04 * maximum(maximum, ΔBIC_by_config)
ypt(v) = round(Y0 + (Y1 - Y0) * v / y_top; digits=2)

svg = String[]
line!(x1, y1, x2, y2; color="#010101", width=1) = push!(svg,
    """<line x1="$x1" y1="$y1" x2="$x2" y2="$y2" stroke="$color" stroke-width="$width" stroke-linecap="round"/>""")
label!(str, x, y; anchor="middle", size=8, extra="") = push!(svg,
    """<text x="$x" y="$y" font-family="ArialMT, Arial" font-size="$size" fill="#010101" text-anchor="$anchor"$extra>$str</text>""")

for t in 0:5000:15000
    line!(X0, ypt(t), X1, ypt(t); color="#cccccc", width=0.5)
    line!(X0, ypt(t), X0 + 1.79, ypt(t))
    line!(X1, ypt(t), X1 - 1.79, ypt(t))
    label!(t, 337.8, t == 0 ? 203.46 : ypt(t) + 2.66; anchor="end")
end
for x in X_CONFIG
    line!(x, Y0, x, Y0 - 1.79)
    line!(x, Y1, x, Y1 + 1.79)
end
push!(svg, """<rect x="$X0" y="$Y1" width="$(round(X1 - X0; digits=2))" height="$(round(Y0 - Y1; digits=2))" fill="none" stroke="#010101"/>""")

rng = MersenneTwister(20260915)   # dot jitter
println("ΔBIC from full: median [IQR], mean ± SEM")
for (cfg, x, y) in zip(CONFIG_ORDER, X_CONFIG, ΔBIC_by_config)
    q1, q2, q3 = quantile(y, (0.25, 0.5, 0.75))
    @printf("  %-5s n = %d: %.0f [%.0f, %.0f], %.0f ± %.0f\n",
            cfg, length(y), q2, q1, q3, mean(y), std(y) / sqrt(length(y)))
    cfg == "full" && continue   # reference, 0 for every rat
    lo, hi = extrema(filter(v -> q1 - 1.5(q3 - q1) <= v <= q3 + 1.5(q3 - q1), y))
    l, r = round.(x .+ (-BOX_W, BOX_W) ./ 2; digits=2)
    for (a, b) in ((q1, lo), (q3, hi))
        line!(x, ypt(a), x, ypt(b); width=0.75)
        line!(x - CAP_W / 2, ypt(b), x + CAP_W / 2, ypt(b); width=0.75)
    end
    push!(svg, """<rect x="$l" y="$(ypt(q3))" width="$BOX_W" height="$(round(ypt(q1) - ypt(q3); digits=2))" fill="#4783b5" fill-opacity="0.85" stroke="#010101" stroke-width="0.75"/>""")
    line!(l, ypt(q2), r, ypt(q2); width=0.75)
    for v in y
        push!(svg, """<circle cx="$(round(x + JITTER * (rand(rng) - 0.5); digits=2))" cy="$(ypt(v))" r="$DOT_R" fill="#404040" fill-opacity="0.65"/>""")
    end
end

zero_sub = """<tspan font-family="MyriadPro-Regular, 'Myriad Pro'">₀</tspan>"""
for (str, x) in zip(["full", "τ", "a" * zero_sub, "τ_a" * zero_sub, "v", "B"], X_CONFIG)
    label!(str, x, 209.0)
end
label!("Tied DDM parameters", 468.7, 217.25)
label!("ΔBIC from full model", (X0 + X1) / 2, 29.07)
label!("ΔBIC", 0, 0; extra=""" transform="translate(309.3 117.94) rotate(-90)\"""")
push!(svg, """<text x="309.45" y="10.3" font-family="Arial-BoldMT, Arial" font-weight="700" font-size="12" fill="#231f20">B</text>""")

box_stem = joinpath(results_dir, "bic_change_from_full_box")
write(box_stem * ".svg", """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $(ARTBOARD[1]) $(ARTBOARD[2])">
$(join(svg, "\n"))
</svg>
""")
run(`rsvg-convert -w 2400 -b white $(box_stem * ".svg") -o $(box_stem * ".png")`)

# Winning config per rat; ΔBIC_to_next is NaN when there is no second-best.

winners_rows = NamedTuple[]
for sub in groupby(df, :rat)
    isempty(sub) && continue
    best_row = sub[argmin(sub.bic), :]
    deltas_sorted = sort(sub.ΔBIC)
    push!(winners_rows, (
        rat          = best_row.rat,
        winning_tied = best_row.tied,
        winning_bic  = best_row.bic,
        ΔBIC_to_next = length(deltas_sorted) >= 2 ? deltas_sorted[2] : NaN,
        n_trials     = best_row.n_trials,
    ))
end
winners = DataFrame(winners_rows)
sort!(winners, :n_trials)

CSV.write(joinpath(results_dir, "bic_winners.csv"), winners)

@info "Wrote plots to $results_dir"
@info "Winning config per rat:"
show(winners; allrows=true, allcols=true)
println()
