"""
Fast training-set generator for BayesFlow occurrence rate inference.

Replicates the Python ExoplanetSimulator + simulate_sobol pipeline in Julia
for ~20-50x speedup.  Outputs an NPZ file that occ_model.py can load directly.

Usage
-----
    julia -t auto simulate_training.jl config.json output.npz

config.json fields
------------------
    prior_lower    : [Float64...]     — lower prior bounds
    prior_upper    : [Float64...]     — upper prior bounds
    rp_bin_edges   : [Float64...]     — output histogram bin edges
    sigma_max      : Float64          — max fractional radius noise (default 0.10)
    n_stars_min    : Int              — min stars per simulation
    n_stars_max    : Int              — max stars per simulation
    n_samples      : Int              — number of unique Sobol thetas
    n_repeats      : Int              — likelihood repeats per theta
    comp_fname     : String           — path to completeness FITS
    stellar_fname  : String           — path to stellar catalog CSV
    seed           : Int (optional)   — RNG seed (default 42)

Output NPZ keys (matching Python simulate_sobol)
-------------------------------------------------
    theta          : (n_total, n_params) Float64
    x_planets      : (n_total, n_rp_bins) Float64
    x_comp         : (n_total, n_per * n_rad) Float64
    x_comp_std     : (n_total, n_per * n_rad) Float64
    n_stars        : (n_total, 1) Float64
    n_planets      : (n_total, 1) Float64

Dependencies: FITSIO, JSON, Sobol, NPZ, CSV
    ] add FITSIO JSON Sobol NPZ CSV
"""

using FITSIO
using JSON
using Sobol
using NPZ
using Random
using LinearAlgebra
using Base.Threads

# ──────────────────────────────────────────────────────────────────────────────
# Load data
# ──────────────────────────────────────────────────────────────────────────────

function load_completeness(fname::String)
    f = FITS(fname)
    # FITS is column-major; Python transposes (0,2,1) after reading
    # Julia FITSIO reads in column-major order, so axes are reversed
    # relative to Python's row-major read.
    data = read(f[1])  # (NRP, NPER, n_stars) in Julia memory layout
    hdr = read_header(f[1])
    close(f)

    n_per = Int(hdr["NPER"])
    n_rad = Int(hdr["NRP"])
    n_stars = size(data, 3)

    # We want comp[star, per, rad] to match Python's probtot[star, per, rad]
    # after its transpose(0,2,1).
    # Python reads (n_stars, NRP, NPER) then transposes to (n_stars, NPER, NRP).
    # Julia FITSIO gives us (NRP, NPER, n_stars).
    # So comp[star, per, rad] = data[rad, per, star].
    comp = permutedims(data, (3, 2, 1))  # (n_stars, n_per, n_rad)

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
# Period distribution (Howard+2012)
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

function sample_period(pcdf::PeriodCDF, rng::AbstractRNG, n::Int)
    u = rand(rng, n) .* pcdf.cdf[end]
    # Linear interpolation: interp(u, cdf, grid)
    periods = similar(u)
    for i in 1:n
        # Binary search in cdf
        idx = searchsortedfirst(pcdf.cdf, u[i])
        idx = clamp(idx, 2, length(pcdf.cdf))
        # Linear interp
        t = (u[i] - pcdf.cdf[idx-1]) / (pcdf.cdf[idx] - pcdf.cdf[idx-1] + 1e-30)
        periods[i] = pcdf.grid[idx-1] + t * (pcdf.grid[idx] - pcdf.grid[idx-1])
    end
    return periods
end

# Precompute period CDFs
const PCDF_SE = build_period_cdf(0.26, 2.5, 4.10)
const PCDF_SN = build_period_cdf(0.17, 1.94, 11.12)

# ──────────────────────────────────────────────────────────────────────────────
# Simulator
# ──────────────────────────────────────────────────────────────────────────────

function digitize_clamp(val::Float64, edges::Vector{Float64}, n_bins::Int)::Int
    # Equivalent to np.clip(np.digitize(val, edges), 0, n_bins-1) + 1 (1-indexed)
    # searchsortedlast: last index where edges[idx] <= val (matches np.digitize for increasing edges)
    bin = searchsortedlast(edges, val)
    return clamp(bin, 1, n_bins)
end

function simulate_one!(
    theta::Vector{Float64},
    fixed::Dict{String,Float64},
    star_mask::Vector{Bool},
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
    n_planets_total = 0

    # Collect star indices for detected planets
    star_indices = Int[]  # indices of selected stars (1-indexed)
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

    for (local_idx, star_id) in enumerate(star_indices)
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
                period = sample_period(PCDF_SE, rng, 1)[1]
            else
                period = sample_period(PCDF_SN, rng, 1)[1]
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

            # Histogram into output bins
            h_bin = searchsortedfirst(rp_bin_edges, noisy_radius) - 1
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

function main()
    if length(ARGS) < 2
        println("Usage: julia -t auto simulate_training.jl config.json output.npz")
        exit(1)
    end

    cfg = JSON.parsefile(ARGS[1])
    outpath = ARGS[2]

    prior_lower  = Float64.(cfg["prior_lower"])
    prior_upper  = Float64.(cfg["prior_upper"])
    rp_bin_edges = Float64.(cfg["rp_bin_edges"])
    sigma_max    = get(cfg, "sigma_max", 0.10)
    n_stars_min  = Int(cfg["n_stars_min"])
    n_stars_max  = Int(cfg["n_stars_max"])
    n_samples    = Int(cfg["n_samples"])
    n_repeats    = Int(get(cfg, "n_repeats", 1))
    seed         = Int(get(cfg, "seed", 42))
    comp_fname   = cfg["comp_fname"]
    stellar_fname = cfg["stellar_fname"]

    # Free and fixed parameter handling
    free_param_names = String.(cfg["free_params"])
    fixed_raw = get(cfg, "fixed_params", Dict())
    fixed = Dict{String,Float64}(String(k) => Float64(v) for (k, v) in fixed_raw)

    n_params  = length(prior_lower)
    n_rp_bins = length(rp_bin_edges) - 1
    n_total   = n_samples * n_repeats

    println("Loading completeness from $comp_fname...")
    comp_f64, c_pers, c_radii = load_completeness(comp_fname)
    comp = Float32.(comp_f64)
    n_stars_total, n_per, n_rad = size(comp)
    n_flat = n_per * n_rad

    # Precompute flattened completeness in C-order (period varies slowly,
    # radius varies fast) to match Python's row-major reshape.
    # Julia is column-major, so we swap rad/per before reshape.
    comp_for_flat = permutedims(comp, (1, 3, 2))  # (n_stars, n_rad, n_per)
    comp_flat     = reshape(comp_for_flat, n_stars_total, n_flat)
    comp_sq_flat  = comp_flat .^ 2

    println("Loading stellar catalog from $stellar_fname...")
    n_stars_cat = count_stars(stellar_fname)
    @assert n_stars_cat == n_stars_total "Star count mismatch: catalog=$n_stars_cat, completeness=$n_stars_total"

    if n_stars_max > n_stars_total
        n_stars_max = n_stars_total
    end

    println("Generating $n_samples Sobol thetas...")
    thetas_unique = sobol_samples(prior_lower, prior_upper, n_samples)

    # Expand with repeats
    if n_repeats > 1
        thetas = repeat(thetas_unique, inner=(n_repeats, 1))
    else
        thetas = thetas_unique
    end
    @assert size(thetas, 1) == n_total

    println("Simulating $n_total draws on $(nthreads()) threads...")
    println("  n_stars_min=$n_stars_min  n_stars_max=$n_stars_max")
    println("  n_params=$n_params  n_rp_bins=$n_rp_bins")

    # Allocate output arrays
    out_theta    = Matrix{Float64}(undef, n_total, n_params)
    out_planets  = Matrix{Float64}(undef, n_total, n_rp_bins)
    out_comp     = Matrix{Float64}(undef, n_total, n_flat)
    out_comp_std = Matrix{Float64}(undef, n_total, n_flat)
    out_nstars   = Matrix{Float64}(undef, n_total, 1)
    out_nplanets = Matrix{Float64}(undef, n_total, 1)

    # Progress tracking
    progress = Threads.Atomic{Int}(0)
    t0 = time()

    @threads for i in 1:n_total
        rng = MersenneTwister(seed + i)

        theta = thetas[i, :]

        # Draw n_stars log-uniformly (or fixed if min == max)
        if n_stars_min == n_stars_max
            n_stars = n_stars_min
        else
            log_n = log(n_stars_min) + rand(rng) * (log(n_stars_max) - log(n_stars_min))
            n_stars = min(round(Int, exp(log_n)), n_stars_total)
        end

        # Random star selection
        star_mask = falses(n_stars_total)
        selected = randperm(rng, n_stars_total)[1:n_stars]
        for s in selected
            star_mask[s] = true
        end

        # Output buffers (thread-local via the loop)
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
    println("Simulation complete in $(round(elapsed/60, digits=1)) minutes")
    println("  $(round(n_total/elapsed, digits=1)) sims/sec")

    println("Saving to $outpath...")
    npzwrite(outpath, Dict(
        "theta"      => out_theta,
        "x_planets"  => out_planets,
        "x_comp"     => out_comp,
        "x_comp_std" => out_comp_std,
        "n_stars"    => out_nstars,
        "n_planets"  => out_nplanets,
    ))

    println("Done. Output shape: ($n_total, $n_params) thetas, ($n_total, $n_rp_bins) histograms")
end

using Distributions  # for Poisson
main()
