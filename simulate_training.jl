"""
Fast training-set generator for BayesFlow occurrence rate inference.

Usage
-----
    julia --project=. -t auto simulate_training.jl configs/6param.json [output_dir]

    configs/6param.json  — run config specifying data paths, sample sizes, seed
    output_dir           — where to write output NPZ files (default: current directory)

The script reads model priors and architecture from model_configs.json (same
directory as this script), then generates both train and validation datasets
in one run.

Output
------
    {output_dir}/{model}_train.npz
    {output_dir}/{model}_val.npz

Each NPZ contains: theta, x_planets, x_comp, x_comp_std, n_stars, n_planets
"""

using FITSIO
using JSON
using Sobol
using HDF5
using Random
using LinearAlgebra
using Base.Threads
using Distributions  # for Poisson

# ──────────────────────────────────────────────────────────────────────────────
# Load data
# ──────────────────────────────────────────────────────────────────────────────

function load_completeness(fname::String)
    f = FITS(fname)
    # FITS is column-major; Python transposes (0,2,1) after reading
    # Julia FITSIO reads in column-major order, so axes are reversed
    # relative to Python's row-major read.
    data = read(f[1])  # (NPER, NRP, n_stars) in Julia memory layout
    hdr = read_header(f[1])
    close(f)

    n_per = Int(hdr["NPER"])
    n_rad = Int(hdr["NRP"])
    n_stars = size(data, 3)

    # We want comp[star, per, rad] to match Python's probtot[star, per, rad]
    # after its transpose(0,2,1).
    # Python reads (n_stars, NRP, NPER) then transposes to (n_stars, NPER, NRP).
    # Julia FITSIO gives us (NPER, NRP, n_stars).
    # So comp[star, per, rad] = data[per, rad, star] → permutedims (3,1,2).
    comp = permutedims(data, (3, 1, 2))  # (n_stars, n_per, n_rad)

    min_per = Float64(hdr["MINPER"])
    max_per = Float64(hdr["MAXPER"])
    min_rp  = Float64(hdr["MINRP"])
    max_rp  = Float64(hdr["MAXRP"])

    # geomspace
    c_pers  = exp.(range(log(min_per), log(max_per), length=n_per))
    c_radii = exp.(range(log(min_rp),  log(max_rp),  length=n_rad))

    return comp, c_pers, c_radii
end

function count_stars(fname::String)::Int
    # Count lines minus header
    n = 0
    open(fname) do io
        for _ in eachline(io)
            n += 1
        end
    end
    return n - 1  # subtract header
end

# ──────────────────────────────────────────────────────────────────────────────
# Period distribution (Dattilo+2023)
# ──────────────────────────────────────────────────────────────────────────────

struct PeriodCDF
    grid::Vector{Float64}
    cdf::Vector{Float64}
end

function build_period_cdf(beta, gamma, P0; n_grid=500)
    grid = exp.(range(log(1.0), log(500.0), length=n_grid))
    pdf = [p^beta * (1 - exp(-(p/P0)^gamma)) for p in grid]
    # Cumulative integral in log-space
    logp = log.(grid)
    cdf = zeros(n_grid)
    for i in 2:n_grid
        cdf[i] = cdf[i-1] + 0.5 * (pdf[i-1] + pdf[i]) * (logp[i] - logp[i-1])
    end
    return PeriodCDF(grid, cdf)
end

function sample_period(pcdf::PeriodCDF, rng::AbstractRNG)::Float64
    u = rand(rng) * pcdf.cdf[end]
    idx = searchsortedfirst(pcdf.cdf, u)
    idx = clamp(idx, 2, length(pcdf.cdf))
    t = (u - pcdf.cdf[idx-1]) / (pcdf.cdf[idx] - pcdf.cdf[idx-1] + 1e-30)
    return pcdf.grid[idx-1] + t * (pcdf.grid[idx] - pcdf.grid[idx-1])
end

# Precompute period CDFs
const PCDF_SE = build_period_cdf(0.26, 2.5, 4.10)
const PCDF_SN = build_period_cdf(0.17, 1.94, 11.12)

# ──────────────────────────────────────────────────────────────────────────────
# Simulator
# ──────────────────────────────────────────────────────────────────────────────

function digitize_clamp(val::Float64, edges::Vector{Float64}, n_bins::Int)::Int
    # Equivalent to np.clip(np.digitize(val, edges), 0, n_bins-1), but 1-indexed.
    # np.digitize = searchsorted(side='right') = first index where edges[i] > val.
    # In Julia: searchsortedlast gives last index where edges[i] <= val,
    # so searchsortedlast + 1 = first index where edges[i] > val (1-indexed).
    return clamp(searchsortedlast(edges, val) + 1, 1, n_bins)
end

function simulate_one!(
    theta::Vector{Float64},
    fixed::Dict{String,Float64},
    star_mask::AbstractVector{Bool},
    n_stars::Int,
    comp::Array{Float32, 3},
    comp_flat::Matrix{Float32},
    comp_sq_flat::Matrix{Float32},
    c_radii::Vector{Float64},
    c_pers::Vector{Float64},
    rp_bin_edges::Vector{Float64},
    sigma_max::Float64,
    free_param_names::Vector{String},
    rng::AbstractRNG,
    # output buffers
    out_hist::Vector{Float64},
    out_comp::Vector{Float64},
    out_comp_std::Vector{Float64},
)
    n_stars_total = size(comp, 1)
    n_per = size(comp, 2)
    n_rad = size(comp, 3)
    n_rp_bins = length(rp_bin_edges) - 1
    sigma_min = 0.02

    # Build full parameter set from free theta + fixed values
    # Canonical order: w0, mu_se, mu_sn, sigma_se, sigma_sn, occ_rate
    all_param_names = ["w0", "mu_se", "mu_sn", "sigma_se", "sigma_sn", "occ_rate"]
    params = Dict{String,Float64}()
    ti = 1
    for name in all_param_names
        if name in free_param_names
            params[name] = theta[ti]
            ti += 1
        else
            params[name] = fixed[name]
        end
    end

    w0       = params["w0"]
    mu_se    = params["mu_se"]
    mu_sn    = params["mu_sn"]
    sigma_se = params["sigma_se"]
    sigma_sn = params["sigma_sn"]
    occ_rate = params["occ_rate"]

    # ── Avg/std completeness via matmul ──
    # c_norm = star_mask / n_stars (as Float32 row vector)
    inv_n = Float32(1.0 / n_stars)

    # avg_flat = c_norm' * comp_flat   → (n_per*n_rad,)
    # Use BLAS: comp_flat is (n_stars_total, n_per*n_rad)
    n_flat = n_per * n_rad
    fill!(out_comp, 0.0)
    fill!(out_comp_std, 0.0)

    avg_flat  = zeros(Float32, n_flat)
    avg_sq    = zeros(Float32, n_flat)
    @inbounds for s in 1:n_stars_total
        if star_mask[s]
            for j in 1:n_flat
                avg_flat[j] += comp_flat[s, j]
                avg_sq[j]   += comp_sq_flat[s, j]
            end
        end
    end
    @inbounds for j in 1:n_flat
        avg_flat[j] *= inv_n
        avg_sq[j]   *= inv_n
        out_comp[j]     = Float64(avg_flat[j])
        out_comp_std[j] = Float64(sqrt(max(avg_sq[j] - avg_flat[j]^2, 0.0f0)))
    end

    # ── Generate planets ──
    fill!(out_hist, 0.0)

    # Collect star indices
    star_indices = Int[]
    @inbounds for s in 1:n_stars_total
        if star_mask[s]
            push!(star_indices, s)
        end
    end

    # Log-space parameters
    loc_se   = log10(mu_se)
    scale_se = sqrt(log(1 + (sigma_se / mu_se)^2)) / log(10)
    loc_sn   = log10(mu_sn)
    scale_sn = sqrt(log(1 + (sigma_sn / mu_sn)^2)) / log(10)

    detected_count = 0

    for star_id in star_indices
        np_star = rand(rng, Poisson(occ_rate))
        if np_star == 0
            continue
        end

        for _ in 1:np_star
            # SE or SN?
            is_se = rand(rng) < w0

            # Draw radius in log10 space
            if is_se
                log_r = loc_se + scale_se * randn(rng)
            else
                log_r = loc_sn + scale_sn * randn(rng)
            end
            radius = 10.0^log_r

            # Radius cut
            if radius <= 0.5 || radius >= 22.0
                continue
            end

            # Draw period
            if is_se
                period = sample_period(PCDF_SE, rng)
            else
                period = sample_period(PCDF_SN, rng)
            end

            # Bin into completeness grid
            r_bin = digitize_clamp(radius, c_radii, n_rad)
            p_bin = digitize_clamp(period, c_pers, n_per)

            # Detection probability
            p_det = comp[star_id, p_bin, r_bin]
            if rand(rng) >= p_det
                continue
            end

            # Radius noise
            frac_sigma = abs(sigma_min + (sigma_max - sigma_min) * (1 - p_det))
            noisy_radius = radius * exp(randn(rng) * frac_sigma)

            # Histogram into output bins (searchsortedlast matches np.histogram:
            # bin k covers [edges[k], edges[k+1]))
            h_bin = searchsortedlast(rp_bin_edges, noisy_radius)
            if h_bin >= 1 && h_bin <= n_rp_bins
                out_hist[h_bin] += 1.0
                detected_count += 1
            end
        end
    end

    return detected_count
end

# ──────────────────────────────────────────────────────────────────────────────
# Sobol sampling
# ──────────────────────────────────────────────────────────────────────────────

function sobol_samples(prior_lower, prior_upper, n_samples)
    d = length(prior_lower)
    sob = SobolSeq(d)
    # Skip the first point (origin)
    skip(sob, n_samples)
    thetas = Matrix{Float64}(undef, n_samples, d)
    for i in 1:n_samples
        x = next!(sob)
        for j in 1:d
            thetas[i, j] = prior_lower[j] + x[j] * (prior_upper[j] - prior_lower[j])
        end
    end
    return thetas
end

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

function run_simulation(
    n_samples, n_repeats, seed,
    prior_lower, prior_upper, rp_bin_edges, sigma_max,
    n_stars_min, n_stars_max, n_stars_total,
    free_param_names, fixed,
    comp, comp_flat, comp_sq_flat, c_radii, c_pers,
)
    n_params  = length(prior_lower)
    n_rp_bins = length(rp_bin_edges) - 1
    n_flat    = size(comp_flat, 2)
    n_total   = n_samples * n_repeats

    thetas_unique = sobol_samples(prior_lower, prior_upper, n_samples)
    thetas = n_repeats > 1 ? repeat(thetas_unique, inner=(n_repeats, 1)) : thetas_unique
    @assert size(thetas, 1) == n_total

    out_theta    = Matrix{Float64}(undef, n_total, n_params)
    out_planets  = Matrix{Float64}(undef, n_total, n_rp_bins)
    out_comp     = Matrix{Float64}(undef, n_total, n_flat)
    out_comp_std = Matrix{Float64}(undef, n_total, n_flat)
    out_nstars   = Matrix{Float64}(undef, n_total, 1)
    out_nplanets = Matrix{Float64}(undef, n_total, 1)

    progress = Threads.Atomic{Int}(0)
    t0 = time()

    @threads for i in 1:n_total
        rng = MersenneTwister(seed + i)
        theta = thetas[i, :]

        if n_stars_min == n_stars_max
            n_stars = n_stars_min
        else
            log_n = log(n_stars_min) + rand(rng) * (log(n_stars_max) - log(n_stars_min))
            n_stars = min(round(Int, exp(log_n)), n_stars_total)
        end

        star_mask = falses(n_stars_total)
        selected = randperm(rng, n_stars_total)[1:n_stars]
        for s in selected; star_mask[s] = true; end

        hist_buf     = zeros(Float64, n_rp_bins)
        comp_buf     = zeros(Float64, n_flat)
        comp_std_buf = zeros(Float64, n_flat)

        n_det = simulate_one!(
            theta, fixed, star_mask, n_stars,
            comp, comp_flat, comp_sq_flat,
            c_radii, c_pers, rp_bin_edges, sigma_max,
            free_param_names, rng,
            hist_buf, comp_buf, comp_std_buf,
        )

        out_theta[i, :]    = theta
        out_planets[i, :]  = hist_buf
        out_comp[i, :]     = comp_buf
        out_comp_std[i, :] = comp_std_buf
        out_nstars[i, 1]   = Float64(n_stars)
        out_nplanets[i, 1] = Float64(n_det)

        p = Threads.atomic_add!(progress, 1)
        if (p + 1) % 10_000 == 0
            elapsed = time() - t0
            rate = (p + 1) / elapsed
            eta = (n_total - p - 1) / rate
            println("  $(p+1)/$n_total  ($(round(rate, digits=1))/s, ETA $(round(eta/60, digits=1)) min)")
        end
    end

    elapsed = time() - t0
    println("  Done in $(round(elapsed/60, digits=1)) min ($(round(n_total/elapsed, digits=1)) sims/sec)")

    return Dict(
        "theta"      => out_theta,
        "x_planets"  => out_planets,
        "x_comp"     => out_comp,
        "x_comp_std" => out_comp_std,
        "n_stars"    => out_nstars,
        "n_planets"  => out_nplanets,
    )
end


function main()
    if length(ARGS) < 1
        println("Usage: julia --project=. -t auto simulate_training.jl configs/6param.json [output_dir]")
        println("  configs/6param.json  — run config (paths, sample sizes, seed)")
        println("  output_dir           — where to write NPZ files (default: current directory)")
        println("Reads model definition (priors, architecture) from model_configs.json")
        println("Writes: {output_dir}/{model}_train.npz and {output_dir}/{model}_val.npz")
        exit(1)
    end

    run_cfg_path = ARGS[1]
    output_dir   = length(ARGS) >= 2 ? ARGS[2] : "."

    # ── Load the run config (paths, sample sizes) ────────────────────────────
    run_cfg = JSON.parsefile(run_cfg_path)
    model_name    = run_cfg["model"]
    stellar_fname = run_cfg["stellar_fname"]
    comp_fname    = run_cfg["comp_fname"]
    n_train       = Int(run_cfg["n_train"])
    n_val         = Int(run_cfg["n_val"])
    seed          = Int(get(run_cfg, "seed", 42))

    # ── Load model definition (priors, architecture) from model_configs.json ─
    # Look for model_configs.json next to this script
    script_dir   = dirname(abspath(@__FILE__))
    mc_path      = joinpath(script_dir, "model_configs.json")
    mc           = JSON.parsefile(mc_path)
    model_def    = mc["models"][model_name]
    param_order  = String.(mc["param_order"])
    priors       = mc["priors"]
    defaults     = mc["defaults"]
    sigma_max    = Float64(mc["sigma_max"])
    bin_edges    = mc["rp_bin_edges"]

    free_param_names = String.(model_def["free_params"])
    rp_bin_edges     = Float64.(bin_edges[model_def["rp_bins"]])

    prior_lower = Float64[priors[p][1] for p in free_param_names]
    prior_upper = Float64[priors[p][2] for p in free_param_names]

    fixed = Dict{String,Float64}()
    for p in param_order
        if !(p in free_param_names)
            fixed[p] = Float64(defaults[p])
        end
    end

    n_stars_min = Int(model_def["n_stars_min"])
    n_stars_max = Int(model_def["n_stars_max"])

    println("=" ^ 60)
    println("Model:        $model_name")
    println("Free params:  $free_param_names")
    println("n_train:      $n_train")
    println("n_val:        $n_val")
    println("n_stars:      [$n_stars_min, $n_stars_max]")
    println("=" ^ 60)

    # ── Load data ────────────────────────────────────────────────────────────
    println("Loading completeness from $comp_fname...")
    comp_f64, c_pers, c_radii = load_completeness(comp_fname)
    comp = Float32.(comp_f64)
    n_stars_total, n_per, n_rad = size(comp)
    n_flat = n_per * n_rad

    comp_for_flat = permutedims(comp, (1, 3, 2))
    comp_flat     = reshape(comp_for_flat, n_stars_total, n_flat)
    comp_sq_flat  = comp_flat .^ 2

    println("Loading stellar catalog from $stellar_fname...")
    n_stars_cat = count_stars(stellar_fname)
    @assert n_stars_cat == n_stars_total "Star count mismatch: catalog=$n_stars_cat, completeness=$n_stars_total"

    if n_stars_max > n_stars_total
        n_stars_max = n_stars_total
    end

    shared_args = (
        prior_lower, prior_upper, rp_bin_edges, sigma_max,
        n_stars_min, n_stars_max, n_stars_total,
        free_param_names, fixed,
        comp, comp_flat, comp_sq_flat, c_radii, c_pers,
    )

    mkpath(output_dir)
    train_path = joinpath(output_dir, "$(model_name)_train.h5")
    val_path   = joinpath(output_dir, "$(model_name)_val.h5")

    # ── Training set ─────────────────────────────────────────────────────────
    println("\nGenerating training set ($n_train samples)...")
    train_data = run_simulation(n_train, 1, seed, shared_args...)
    h5open(train_path, "w") do f
        for (k, v) in train_data
            f[k] = v
        end
    end
    println("Saved $train_path")

    # ── Validation set ───────────────────────────────────────────────────────
    println("\nGenerating validation set ($n_val samples)...")
    val_data = run_simulation(n_val, 1, seed + 100_000, shared_args...)
    h5open(val_path, "w") do f
        for (k, v) in val_data
            f[k] = v
        end
    end
    println("Saved $val_path")

    println("\nDone.")
end

main()
