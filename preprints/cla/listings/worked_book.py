book = (
    CLA.problem(mu, Sigma)
    .bounds(-0.03, 0.05)
    .budget()
    .inequality(in_tech[None, :], 0.06)
    .leverage(1.3)
    .trace()
)
binds = sum(tp.active_ineq[0] for tp in book.turning_points)
gross = sum(abs(tp.weights).sum() > 1.3 - 1e-9 for tp in book.turning_points)
print(len(book), "turning points; the cap binds at", binds,
      "and the gross cap at", gross)
_, w = book.frontier.max_sharpe
print(f"max Sharpe: gross {abs(w).sum():.2f}, the ten names {in_tech @ w:.3f},",
      (w > 1e-9).sum(), "long,", (w < -1e-9).sum(), "short")
