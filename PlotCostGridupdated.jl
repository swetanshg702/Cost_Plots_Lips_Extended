include("Config2.jl")
include("BlockQP.jl")
using .BlockQP
using LinearAlgebra

const pad_margin = 0.2

function js_number(x::Real)
    xf = Float64(x)
    isnan(xf)  && return "null"
    isinf(xf)  && return xf > 0 ? "1e308" : "-1e308"
    return repr(xf)
end
js_array(v) = "[" * join(js_number.(v), ", ") * "]"
jsmat(M)    = "[" * join(["[" * join(js_number.(M[r,:]), ", ") * "]" for r in 1:size(M,1)], ", ") * "]"
finite_min(v) = (vals = filter(isfinite, Float64.(v)); isempty(vals) ? 0.0 : minimum(vals))

# A cell is safe if it and all 4 cardinal neighbours are finite.
# This excludes boundary cells so the steep slope at the constraint edge
# never inflates L. Step-1 and step-2 offsets are used so kinks between
# active-constraint regions are caught reliably.
function estimate_lipschitz(Jmat::Matrix{Float64}, h::Float64)
    ny, nx  = size(Jmat)
    is_safe = falses(ny, nx)

    for j in 2:ny-1, i in 2:nx-1
        if isfinite(Jmat[j,i]) && isfinite(Jmat[j-1,i]) &&
           isfinite(Jmat[j+1,i]) && isfinite(Jmat[j,i-1]) && isfinite(Jmat[j,i+1])
            is_safe[j,i] = true
        end
    end

    n_safe = count(is_safe)
    if n_safe == 0
        @warn "No safe interior cells found, returning L = 1.0"
        return 1.0
    end

    offsets = [
        ( 1,  0), (-1,  0), ( 0,  1), ( 0, -1),
        ( 1,  1), ( 1, -1), (-1,  1), (-1, -1),
        ( 2,  0), (-2,  0), ( 0,  2), ( 0, -2),
        ( 2,  1), ( 2, -1), (-2,  1), (-2, -1),
        ( 1,  2), ( 1, -2), (-1,  2), (-1, -2),
        ( 2,  2), ( 2, -2), (-2,  2), (-2, -2)
    ]

    L = 0.0
    for j in 1:ny, i in 1:nx
        is_safe[j,i] || continue
        v0 = Jmat[j,i]
        for (dj, di) in offsets
            nj, ni = j + dj, i + di
            if 1 <= nj <= ny && 1 <= ni <= nx && is_safe[nj,ni]
                L = max(L, abs(v0 - Jmat[nj,ni]) / (h * sqrt(dj^2 + di^2)))
            end
        end
    end

    if L == 0.0
        @warn "L came out 0, returning L = 1.0"
        return 1.0
    end

    println("  Lipschitz constant: L = $(round(L; digits=4))  ($n_safe safe cells)")
    return L
end

# For each NaN cell in the target grid:
#   J_ext[j,i] = min over all finite source cells k of ( J[k] + L * dist(x, x_k) )
# This is the lower envelope of cones of slope L, which is the tightest
# L-Lipschitz extension consistent with the known data.
# Source and target grids can be different (used here to extend into the padding).
function lipschitz_extend(src_mat::Matrix{Float64},
                          src_x1::Vector{Float64}, src_x2::Vector{Float64},
                          tgt_mat::Matrix{Float64},
                          tgt_x1::Vector{Float64}, tgt_x2::Vector{Float64},
                          L::Float64)
    tny, tnx = size(tgt_mat)
    extended = copy(tgt_mat)
    src = [(j, i) for j in 1:size(src_mat,1), i in 1:size(src_mat,2) if isfinite(src_mat[j,i])]

    for j in 1:tny, i in 1:tnx
        isfinite(tgt_mat[j,i]) && continue
        xq, yq = tgt_x1[i], tgt_x2[j]
        best = Inf
        for (sj, si) in src
            dist = sqrt((xq - src_x1[si])^2 + (yq - src_x2[sj])^2)
            best = min(best, src_mat[sj,si] + L * dist)
        end
        extended[j,i] = isfinite(best) ? best : NaN
    end
    return extended
end

function main()
    xref    = Float64.(xT)
    x1_grid = collect(x_lb[1]:h_grid:x_ub[1])
    x2_grid = collect(x_lb[2]:h_grid:x_ub[2])
    nx, ny  = length(x1_grid), length(x2_grid)

    println("Grid: $nx x $ny = $(nx*ny) points")
    println("Solving QP at each grid point...")

    Jmat = fill(NaN, ny, nx)
    t0   = time()
    done = 0

    for (j, x2) in enumerate(x2_grid)
        for (i, x1) in enumerate(x1_grid)
            masked = NaN
            try
                res    = BlockQP.solve_qp([x1, x2], xref, N_hor;
                                          A=A_sys, B=B_sys, Q=Q_sys, R=R_sys,
                                          x_lb=x_lb, x_ub=x_ub,
                                          u_lb=u_lb, u_ub=u_ub)
                J      = Float64(res.J)
                masked = (isfinite(J) && J < nan_cost_threshold) ? J : NaN
            catch
                masked = NaN
            end
            Jmat[j,i] = masked
            done += 1
            done % 100 == 0 && print("\r  $done/$(nx*ny)  ($(round(time()-t0; digits=1))s)   ")
        end
    end

    println("\nDone in $(round(time()-t0; digits=2)) s")
    println("Feasible: $(count(isfinite, Jmat))  |  NaN: $(count(isnan, Jmat))")

    println("Estimating Lipschitz constant...")
    L = estimate_lipschitz(Jmat, h_grid)

    # Build the padded coordinate grids then embed Jmat into the center.
    # Padding cells stay NaN and get filled by the cone extension below.
    x1_pad   = collect((x_lb[1] - pad_margin):h_grid:(x_ub[1] + pad_margin))
    x2_pad   = collect((x_lb[2] - pad_margin):h_grid:(x_ub[2] + pad_margin))
    nxp, nyp = length(x1_pad), length(x2_pad)

    # argmin on abs diff to avoid float precision issues with findfirst
    i0 = argmin(abs.(x1_pad .- x1_grid[1]))
    j0 = argmin(abs.(x2_pad .- x2_grid[1]))

    Jpad = fill(NaN, nyp, nxp)
    Jpad[j0:j0+ny-1, i0:i0+nx-1] .= Jmat

    println("Padded grid: $nxp x $nyp  (margin = $pad_margin per side)")
    println("Running cone extension over full padded grid...")

    Jext = lipschitz_extend(Jmat, x1_grid, x2_grid, Jpad, x1_pad, x2_pad, L)

    # Split every padded cell into one of three categories for the plot
    raw_x1 = Float64[]; raw_x2 = Float64[]; raw_J = Float64[]  # QP solved
    ext_x1 = Float64[]; ext_x2 = Float64[]; ext_J = Float64[]  # Lip-filled inner NaN holes
    pad_x1 = Float64[]; pad_x2 = Float64[]; pad_J = Float64[]  # Lip-filled outer padding

    for (j, x2) in enumerate(x2_pad), (i, x1) in enumerate(x1_pad)
        in_inner = (i >= i0 && i <= i0+nx-1 && j >= j0 && j <= j0+ny-1)
        ji = j - j0 + 1
        ii = i - i0 + 1
        if in_inner && isfinite(Jmat[ji,ii])
            push!(raw_x1, x1); push!(raw_x2, x2); push!(raw_J, Jmat[ji,ii])
        elseif isfinite(Jext[j,i])
            if in_inner
                push!(ext_x1, x1); push!(ext_x2, x2); push!(ext_J, Jext[j,i])
            else
                push!(pad_x1, x1); push!(pad_x2, x2); push!(pad_J, Jext[j,i])
            end
        end
    end

    println("  QP solved:    $(length(raw_J)) pts")
    println("  Inner filled: $(length(ext_J)) pts")
    println("  Pad filled:   $(length(pad_J)) pts")

    goal_z = finite_min(raw_J)
    box_x  = [x_lb[1], x_ub[1], x_ub[1], x_lb[1], x_lb[1]]
    box_y  = [x_lb[2], x_lb[2], x_ub[2], x_ub[2], x_lb[2]]

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>QP Cost Grid + Lipschitz Extension</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
* { box-sizing:border-box; margin:0; padding:0; }
body { font-family:Arial,sans-serif; background:#f3f3f3; padding:18px 22px; }
h1 { font-size:1.15em; font-weight:700; color:#111;
     border-bottom:2px solid #bbb; padding-bottom:7px; margin-bottom:10px; }
.meta { font-size:12px; color:#555; margin-bottom:12px; line-height:1.9; }
.meta strong { color:#111; }
.grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
.panel { background:#fff; border:1px solid #ccc; border-radius:6px;
         padding:8px; box-shadow:0 2px 8px rgba(0,0,0,.06); }
.plot  { width:100%; height:680px; }
.note  { font-size:11px; color:#777; margin-top:6px; }
@media(max-width:1100px){ .grid{ grid-template-columns:1fr; } }
</style>
</head>
<body>
<h1>QP Cost Grid + Lipschitz Extension</h1>
<div class="meta">
  <strong>Goal xT:</strong> [$(xT[1]), $(xT[2])] &nbsp;&nbsp;
  <strong>Horizon N:</strong> $(N_hor) &nbsp;&nbsp;
  <strong>Spacing h:</strong> $(h_grid) &nbsp;&nbsp;
  <strong>QP domain:</strong> [$(x_lb[1]), $(x_ub[1])]^2 &nbsp;&nbsp;
  <strong>Padded domain:</strong> [$(round(x_lb[1]-pad_margin,digits=2)), $(round(x_ub[1]+pad_margin,digits=2))]^2 &nbsp;&nbsp;
  <strong>u in [$(u_lb), $(u_ub)]</strong><br>
  <strong>QP feasible:</strong> $(length(raw_J)) pts &nbsp;&nbsp;
  <strong>Inner filled:</strong> $(length(ext_J)) pts &nbsp;&nbsp;
  <strong>Pad filled:</strong> $(length(pad_J)) pts &nbsp;&nbsp;
  <strong>L:</strong> $(round(L; digits=4))
</div>
<div class="grid">
  <div class="panel">
    <div id="p3d" class="plot"></div>
    <div class="note">Blue = QP solved &nbsp;| &nbsp;Orange = inner filled &nbsp;| &nbsp;Green = pad filled</div>
  </div>
  <div class="panel">
    <div id="p2d" class="plot"></div>
    <div class="note">Contour over full padded domain. Dashed box = constraint boundary.</div>
  </div>
</div>
<script>
(function(){
  var bx = $(js_array(Float64.(box_x)));
  var by = $(js_array(Float64.(box_y)));

  var traceQP = {
    x:$(js_array(raw_x1)), y:$(js_array(raw_x2)), z:$(js_array(raw_J)),
    type:'scatter3d', mode:'markers', name:'QP solved',
    marker:{
      size:3, color:$(js_array(raw_J)), colorscale:'Viridis',
      colorbar:{ title:'Cost J', thickness:16, len:0.55, y:0.5 }, opacity:0.95
    },
    hovertemplate:'x1=%{x:.3f}<br>x2=%{y:.3f}<br>J=%{z:.4f}<extra>QP solved</extra>'
  };
  var traceExt = {
    x:$(js_array(ext_x1)), y:$(js_array(ext_x2)), z:$(js_array(ext_J)),
    type:'scatter3d', mode:'markers', name:'Inner filled',
    marker:{ size:4, color:'#ff7f0e', opacity:0.85, symbol:'circle-open' },
    hovertemplate:'x1=%{x:.3f}<br>x2=%{y:.3f}<br>J=%{z:.4f}<extra>Inner filled</extra>'
  };
  var tracePad = {
    x:$(js_array(pad_x1)), y:$(js_array(pad_x2)), z:$(js_array(pad_J)),
    type:'scatter3d', mode:'markers', name:'Pad filled',
    marker:{ size:4, color:'#2ca02c', opacity:0.80, symbol:'circle-open' },
    hovertemplate:'x1=%{x:.3f}<br>x2=%{y:.3f}<br>J=%{z:.4f}<extra>Pad filled</extra>'
  };
  var goalTrace3d = {
    x:[$(js_number(xT[1]))], y:[$(js_number(xT[2]))], z:[$(js_number(goal_z))],
    type:'scatter3d', mode:'markers', name:'goal xT',
    marker:{ size:8, color:'red', symbol:'diamond' },
    hovertemplate:'goal x1=%{x}<br>goal x2=%{y}<extra>Goal</extra>'
  };
  var box3d = {
    x:bx, y:by, z:[0,0,0,0,0],
    type:'scatter3d', mode:'lines', name:'constraint box',
    line:{ color:'#000', width:4, dash:'dash' }, hoverinfo:'skip'
  };
  Plotly.newPlot('p3d', [box3d, traceQP, traceExt, tracePad, goalTrace3d], {
    paper_bgcolor:'#fff',
    font:{ family:'Arial,sans-serif', size:11, color:'#222' },
    scene:{
      xaxis:{ title:'Position x1', gridcolor:'#ddd', backgroundcolor:'#f8f8f8' },
      yaxis:{ title:'Velocity x2', gridcolor:'#ddd', backgroundcolor:'#f8f8f8' },
      zaxis:{ title:'Cost J',      gridcolor:'#ddd', backgroundcolor:'#f8f8f8' },
      camera:{ eye:{ x:1.6, y:1.4, z:0.9 } }
    },
    legend:{ bgcolor:'rgba(255,255,255,0.9)', bordercolor:'#ccc', borderwidth:1, font:{size:10} },
    margin:{ t:10, b:10, l:10, r:10 }
  }, { responsive:true, displaylogo:false });

  var contour = {
    type:'contour',
    x:$(js_array(x1_pad)), y:$(js_array(x2_pad)), z:$(jsmat(Jext)),
    name:'cost (extended)', colorscale:'Viridis',
    contours:{ coloring:'heatmap', showlabels:false }, connectgaps:false,
    colorbar:{ title:'Cost J', thickness:16, len:0.6 },
    hovertemplate:'x1=%{x:.3f}<br>x2=%{y:.3f}<br>J=%{z:.4f}<extra></extra>'
  };
  var extDots = {
    type:'scatter', mode:'markers',
    x:$(js_array(ext_x1)), y:$(js_array(ext_x2)), name:'Inner filled',
    marker:{ size:5, color:'#ff7f0e', opacity:0.75, symbol:'circle-open', line:{width:1.5} },
    hovertemplate:'x1=%{x:.3f}<br>x2=%{y:.3f}<extra>Inner filled</extra>'
  };
  var padDots = {
    type:'scatter', mode:'markers',
    x:$(js_array(pad_x1)), y:$(js_array(pad_x2)), name:'Pad filled',
    marker:{ size:5, color:'#2ca02c', opacity:0.75, symbol:'circle-open', line:{width:1.5} },
    hovertemplate:'x1=%{x:.3f}<br>x2=%{y:.3f}<extra>Pad filled</extra>'
  };
  var box2d = {
    type:'scatter', mode:'lines', x:bx, y:by, name:'constraint box',
    line:{ color:'#000', width:2, dash:'dash' }, hoverinfo:'skip'
  };
  var goal2d = {
    type:'scatter', mode:'markers',
    x:[$(js_number(xT[1]))], y:[$(js_number(xT[2]))], name:'goal xT',
    marker:{ size:10, color:'red', symbol:'diamond', line:{color:'#000',width:1} },
    hovertemplate:'goal x1=%{x}<br>goal x2=%{y}<extra>Goal</extra>'
  };
  Plotly.newPlot('p2d', [contour, extDots, padDots, box2d, goal2d], {
    paper_bgcolor:'#fff', plot_bgcolor:'#fff',
    font:{ family:'Arial,sans-serif', size:12, color:'#222' },
    xaxis:{ title:'Position x1', gridcolor:'#ddd', zeroline:false, scaleanchor:'y', scaleratio:1 },
    yaxis:{ title:'Velocity x2', gridcolor:'#ddd', zeroline:false },
    legend:{ bgcolor:'rgba(255,255,255,0.9)', bordercolor:'#ccc', borderwidth:1, font:{size:11} },
    margin:{ t:10, b:50, l:60, r:20 }, hovermode:'closest'
  }, { responsive:true, displaylogo:false });
})();
</script>
</body>
</html>
"""

    out = joinpath(@__DIR__, "cost_grid.html")
    open(out, "w") do f; write(f, html); end
    println("Saved: $out")
end

main()