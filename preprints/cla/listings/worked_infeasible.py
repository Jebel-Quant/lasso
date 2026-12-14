fine = book.frontier.interpolate(20)
print(len(fine.weights), "portfolios on the exact frontier")

from cvxcla import InfeasibleProblemError
try:
    CLA.problem(mu, Sigma).bounds(0.0, 0.001).budget().trace()
except InfeasibleProblemError as err:
    print(type(err).__name__ + ":", err)
