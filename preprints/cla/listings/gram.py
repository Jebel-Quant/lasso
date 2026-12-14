from cvxcla import GramCovariance

returns = 0.01 * rng.standard_normal((4, n)) + 0.001
long_only = dict(lower_bounds=np.zeros(n), upper_bounds=np.ones(n),
                 a=np.ones((1, n)), b=np.ones(1))
cla = CLA(mean=returns.mean(axis=0),
          covariance=np.cov(returns, rowvar=False), **long_only)
ridged = CLA(mean=returns.mean(axis=0),
             covariance=GramCovariance(returns, ridge=1e-4), **long_only)
print("turning points:", len(cla), "| with a ridge:", len(ridged))
