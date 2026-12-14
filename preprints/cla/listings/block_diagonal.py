class BlockDiagonalCovariance(QuadraticForm):
    def solve_free(self, free, rhs):
        out = np.empty_like(np.asarray(rhs, dtype=float))
        for pos, sub in self._free_blocks(free):
            out[pos] = cho_solve(cho_factor(sub), rhs[pos])
        return out

    def rcond_free(self, free):
        eig = np.concatenate(
            [np.linalg.eigvalsh(sub) for _, sub in self._free_blocks(free)],
        )
        return float(eig.min() / eig.max())
