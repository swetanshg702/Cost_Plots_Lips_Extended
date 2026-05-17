module BlockQP

using JuMP, Clarabel, LinearAlgebra
import MathOptInterface
const MOI = MathOptInterface

export solve_qp

# Solves the N-step finite-horizon LQR problem from x0 to xT:
#
#   min  sum_{k=1}^{N} [ 0.5*(x_k-xT)'Q(x_k-xT) + 0.5*R*(u_k-uref)^2 ]
#        + 0.5*(x_{N+1}-xT)'*Qf*(x_{N+1}-xT)
#   s.t. x_{k+1} = A*x_k + B*u_k,   x_1 = x0          (dynamics)
#        x_lb[i] <= x[i,k] <= x_ub[i]  for k=2..N+1   (state bounds, optional)
#        u_lb    <= u[k]   <= u_ub      for k=1..N      (input bounds, optional)
#
# x_lb / x_ub are global length-n vectors (same for every agent).
# u_lb / u_ub are scalars (single input system).
# Pass nothing to omit any constraint.
function solve_qp(x0::Vector{Float64}, xT::Vector{Float64}, N::Int;
                  A::AbstractMatrix, B::AbstractMatrix,
                  Q::AbstractMatrix, R::Real,
                  x_lb::Union{Vector{Float64}, Nothing} = nothing,
                  x_ub::Union{Vector{Float64}, Nothing} = nothing,
                  u_lb::Union{Float64, Nothing} = nothing,
                  u_ub::Union{Float64, Nothing} = nothing)

    n  = size(A, 1)
    b  = vec(B)
    Qf = 100.0 * Q

    Im_A = I(n) - A
    uref = (Im_A[1, 1] * xT[1] + Im_A[1, 2] * xT[2]) / b[1]

    model = Model(Clarabel.Optimizer)
    set_silent(model)

    @variable(model, u[1:N])
    @variable(model, x[1:n, 1:N+1])

    # Initial condition
    @constraint(model, x[:, 1] .== x0)

    # Dynamics
    for k in 1:N
        @constraint(model, x[:, k+1] .== A * x[:, k] .+ b * u[k])
    end

    # State box constraints on predicted trajectory (k=2..N+1)
    # k=1 is skipped — it equals x0 which may itself sit on the boundary
    if x_lb !== nothing
        for k in 2:N+1, i in 1:n
            @constraint(model, x[i, k] >= x_lb[i])
        end
    end
    if x_ub !== nothing
        for k in 2:N+1, i in 1:n
            @constraint(model, x[i, k] <= x_ub[i])
        end
    end

    # Input constraints (all N control steps)
    if u_lb !== nothing
        for k in 1:N
            @constraint(model, u[k] >= u_lb)
        end
    end
    if u_ub !== nothing
        for k in 1:N
            @constraint(model, u[k] <= u_ub)
        end
    end

    # Cost
    @expression(model, cost, 0.0)
    for k in 1:N
        for i in 1:n
            cost += 0.5 * (x[i, k] - xT[i]) * Q[i, i] * (x[i, k] - xT[i])
        end
        cost += 0.5 * R * (u[k] - uref)^2
    end
    for i in 1:n
        cost += 0.5 * (x[i, N+1] - xT[i]) * Qf[i, i] * (x[i, N+1] - xT[i])
    end

    @objective(model, Min, cost)
    optimize!(model)

    status = termination_status(model)
    if !(status in (MOI.OPTIMAL, MOI.LOCALLY_SOLVED, MOI.FEASIBLE_POINT))
        error("QP failed: $status")
    end

    U_sol = reshape([value(u[k]) for k in 1:N],                 (1, N))
    z_sol = reshape([value(x[i, k]) for i in 1:n, k in 1:N+1], (n, N+1))

    return (U_sol = U_sol, z_sol = z_sol, uref = uref, J = objective_value(model))
end

end
