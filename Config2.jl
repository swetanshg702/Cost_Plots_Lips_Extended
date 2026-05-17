# Config.jl
# ─────────────────────────────────────────────────────────────
# Central parameter file for the cost grid plotter.
# Edit this file only — PlotCostGrid.jl reads everything from here.
# ─────────────────────────────────────────────────────────────

using LinearAlgebra

# System matrices
const A_sys = [1.0  0.1; 0.0  1.0]
const B_sys = reshape([0.005, 0.1], (2, 1))

# Cost weights
const Q_sys = Matrix(Diagonal([1.0, 1.0]))
const R_sys = 1.0          # scalar, matches BlockQP

# MPC horizon
const N_hor = 20

# Goal state
const xT = [0.0, 0.0]

# State constraint box
const x_lb = Float64[-2.0, -2.0]
const x_ub = Float64[ 2.0,  2.0]

# Control Constraints
const u_lb = -10.0
const u_ub =  10.0

# Grid spacing over the constraint domain
const h_grid = 0.05

# Cost threshold — solver results above this are treated as NaN
const nan_cost_threshold = 1e10
