# Reconstruction of DOSY NMR signals — Part I

The code is in `Reconstruction_DOSY-NMR1.py`.

## 1. Generation of synthetic data

### Q1. Original signal

The signal $x \in \mathbb{R}^N$, $N = 200$, is read from `data/x.txt`.

### Q2. Exponential sampling of $T$

$$
(\forall n \in \{1, \dots, N\}) \quad T^{(n)} = T_{\min} \exp\left(-(n-1)\,\frac{\log(T_{\min}/T_{\max})}{N-1}\right), \qquad T_{\min} = 1, \; T_{\max} = 1000,
$$

so $T$ goes from $T^{(1)} = 1$ to $T^{(N)} = 1000$.

### Q3. Original signal $x$ as a function of $T$

![](out/x_function_of_T.png)

The signal is made of two peaks, around $T \approx 4$ and $T \approx 30$.

### Q4. Regular sampling of $t$

$$
(\forall m \in \{1, \dots, M\}) \quad t^{(m)} = t_{\min} + \frac{m-1}{M-1}\,(t_{\max} - t_{\min}), \qquad M = 50, \; t_{\min} = 0, \; t_{\max} = 1.5.
$$

### Q5. Matrix $K$

$$
(\forall m, n) \quad K^{(m,n)} = \exp\left(-T^{(n)} t^{(m)}\right), \qquad K \in \mathbb{R}^{50 \times 200}.
$$

### Q6. Noisy data

$$
y = Kx + w, \qquad w \sim \mathcal{N}(0, \sigma^2 I_M), \qquad \sigma = 0.01\, z^{(1)} \text{ with } z = Kx.
$$

Since $t^{(1)} = 0$, $z^{(1)} = \sum_n x^{(n)} = 1$, so $\sigma = 0.01$.

### Q7. Noisy data $y$ as a function of $t$

![](out/y_function_of_t.png)

$y$ decreases with $t$ (sum of decreasing exponentials). For large $t$ the signal is small and the noise becomes visible.

---

## 2. Comparison of regularization strategies

We want to solve

$$
\hat{x} = \underset{x \in \mathbb{R}^N}{\operatorname{argmin}} \; \frac{1}{2}\|Kx - y\|^2 + \beta g(x), \qquad \beta > 0,
$$

with $K \in \mathbb{R}^{M \times N}$, $M = 50$, $N = 200$.

**Forward-backward algorithm (course, slides 25–26 of `cours_ECP_fixed_point.pdf`).** Let $f_2 \in \Gamma_0(\mathbb{R}^N)$ and let $f_1 \in \Gamma_0(\mathbb{R}^N)$ be differentiable with a $\nu$-Lipschitz gradient, with $\operatorname{Argmin}(f_1 + f_2) \neq \emptyset$. Let $\gamma \in \,]0, 2/\nu[$, $\delta = 2 - \frac{\gamma\nu}{2}$ and $\lambda_n \in [0, \delta]$ with $\sum_n \lambda_n(\delta - \lambda_n) = +\infty$. Then the iterates

$$
y_n = x_n - \gamma \nabla f_1(x_n), \qquad x_{n+1} = x_n + \lambda_n \big(\operatorname{prox}_{\gamma f_2}(y_n) - x_n\big)
$$

converge to a minimizer of $f_1 + f_2$.

**Choice of $\gamma$ and $\lambda_n$.** In the code we take $\gamma = 1.9/\nu$ and $\lambda_n = 1$.

- *They satisfy the assumptions of the theorem*: $\gamma = 1.9/\nu \in \,]0, 2/\nu[$, so $\delta = 2 - \frac{1.9}{2} = 1.05$, and $\lambda_n = 1 \in [0, \delta]$ with $\sum_n \lambda_n(\delta - \lambda_n) = \sum_n 0.05 = +\infty$. So the algorithm converges.
- *They make the algorithm as fast as possible.* When $\lambda_n = \lambda$ is constant, the algorithm moves by $\lambda\gamma$ times the gradient at each iteration, so we want $\lambda\gamma$ as large as possible. The theorem imposes $\lambda \le \delta = 2 - \frac{\gamma\nu}{2}$, so
$$
\lambda\gamma \le \Big(2 - \frac{\gamma\nu}{2}\Big)\gamma = \varphi(\gamma), \qquad \varphi'(\gamma) = 2 - \gamma\nu \ge 0 \text{ on } ]0, 2/\nu[.
$$
$\varphi$ is increasing, so the bound is largest when $\gamma$ is close to $2/\nu$, and then $\delta$ is close to $1$, so $\lambda_n = 1$. We take $\gamma = 1.9/\nu$ to stay strictly inside $]0, 2/\nu[$.

**Stopping criterion.** We stop when $\|x_{n+1} - x_n\| \le 10^{-8}\,\|x_n\|$ (or after a maximum number of iterations).

**Reproducibility.** The noise is drawn with `np.random.seed(0)`, so all the values below are obtained again each time the script is run.

---

### 1. Smoothness prior

$$
g(x) = \frac{1}{2}\|Dx\|^2, \qquad [Dx]^{(n)} = x^{(n)} - x^{(n-1)}, \quad x^{(0)} = x^{(N)}.
$$

#### Q1. Existence and uniqueness

Let $F(x) = \frac{1}{2}\|Kx - y\|^2 + \frac{\beta}{2}\|Dx\|^2$. $F$ is quadratic, with

$$
\nabla F(x) = (K^\top K + \beta D^\top D)\,x - K^\top y, \qquad \nabla^2 F = H = K^\top K + \beta D^\top D.
$$

$H$ is positive definite. Indeed, if $x^\top H x = \|Kx\|^2 + \beta\|Dx\|^2 = 0$, then $Dx = 0$ and $Kx = 0$. With the circular convention, $Dx = 0$ means $x^{(n)} = x^{(n-1)}$ for all $n$, so $x = c\,\mathbf{1}$. Then

$$
(Kx)^{(m)} = c \sum_{n=1}^N e^{-T^{(n)} t^{(m)}} \quad \text{with} \quad \sum_{n=1}^N e^{-T^{(n)} t^{(m)}} > 0,
$$

so $Kx = 0$ gives $c = 0$, i.e. $x = 0$.

Hence $F$ is strongly convex, so it is coercive and **the problem has a unique solution**. (For $\beta = 0$, uniqueness is lost because $\operatorname{rank}(K^\top K) \le M = 50 < N = 200$.)

#### Q2. Approach

$F$ is differentiable and strictly convex, so $\hat{x}$ is the unique point such that $\nabla F(\hat{x}) = 0$:

$$
(K^\top K + \beta D^\top D)\,\hat{x} = K^\top y \quad \Longleftrightarrow \quad \hat{x} = (K^\top K + \beta D^\top D)^{-1} K^\top y.
$$

Since $N = 200$ is small, we solve this linear system directly (`np.linalg.solve`).

#### Q3. Restored signal (β = 1)

![](out/smooth_reconstruction.png)

#### Q4. Normalized quadratic error

$$
E(\hat{x}, x) = \frac{\|\hat{x} - x\|^2}{\|x\|^2}
$$

For $\beta = 1$: $\boxed{E(\hat{x}, x) = 0.589}$

#### Q5. Choice of β

We compute $E$ for 30 values of $\beta$ between $10^{-3}$ and $10^{4}$ and keep the best one: $\boxed{\beta = 22.1, \quad E(\hat{x}, x) = 0.464}$

![](out/smooth_error_vs_beta.png)
![](out/smooth_best_reconstruction.png)

The reconstruction is too smooth: the two peaks are flattened and $\hat{x}$ takes negative values, which has no physical meaning for a diffusion distribution.

---

### 2. Smoothness prior + constraints

$$
g(x) = \frac{1}{2}\|Dx\|^2 + \iota_C(x), \qquad C = [x_{\min}, x_{\max}]^N.
$$

#### Q1. Existence and uniqueness

$C$ is a nonempty closed convex set, so $\iota_C \in \Gamma_0(\mathbb{R}^N)$ (and $\beta\,\iota_C = \iota_C$). $F(x) = \frac{1}{2}\|Kx - y\|^2 + \frac{\beta}{2}\|Dx\|^2$ is strongly convex (see 1.Q1). So $F + \iota_C$ is proper, lower semi-continuous and strongly convex: **the problem has a unique solution**.

#### Q2. Approach

There is no closed form because of $\iota_C$. We use the forward-backward algorithm with

$$
f_1(x) = \frac{1}{2}\|Kx - y\|^2 + \frac{\beta}{2}\|Dx\|^2, \qquad f_2 = \iota_C.
$$

- $\nabla f_1(x) = (K^\top K + \beta D^\top D)\,x - K^\top y$ is $\nu$-Lipschitz with $\nu = \lambda_{\max}(K^\top K + \beta D^\top D)$.
- $\operatorname{prox}_{\gamma \iota_C} = P_C$, the projection onto $C$: $\big(P_C(x)\big)^{(n)} = \min\big(\max(x^{(n)}, x_{\min}), x_{\max}\big)$.

$$
y_n = x_n - \gamma\big((K^\top K + \beta D^\top D)\,x_n - K^\top y\big), \qquad x_{n+1} = x_n + \lambda_n\big(P_C(y_n) - x_n\big).
$$

#### Q3. Restored signal (β = 1)

![](out/constr_reconstruction.png)

#### Q4. Normalized quadratic error

For $\beta = 1$: $\boxed{E(\hat{x}, x) = 0.148}$

#### Q5. Choice of β

20 values of $\beta$ between $10^{-3}$ and $10^{4}$: $\boxed{\beta = 0.886, \quad E(\hat{x}, x) = 0.147}$

![](out/constr_error_vs_beta.png)
![](out/constr_best_reconstruction.png)

This is by far the best reconstruction: the constraints remove the negative values, and the two peaks are recovered at the right places.

---

### 3. Sparsity prior

$$
g(x) = \|x\|_1.
$$

#### Q1. Existence and uniqueness

The function $x \mapsto \frac{1}{2}\|Kx - y\|^2 + \beta\|x\|_1$ is continuous, convex and coercive (it is $\ge \beta\|x\|_1 \to +\infty$), so **a solution exists**.

**Uniqueness is not guaranteed**: $\|\cdot\|_1$ is not strictly convex and $K^\top K$ is not invertible ($\operatorname{rank} \le 50 < 200$), so the function is not strictly convex. (All the solutions have the same $K\hat{x}$ and the same $\|\hat{x}\|_1$; uniqueness only holds under extra assumptions on $K$.)

#### Q2. Approach

Forward-backward algorithm with

$$
f_1(x) = \frac{1}{2}\|Kx - y\|^2, \qquad f_2 = \beta\|\cdot\|_1.
$$

- $\nabla f_1(x) = K^\top(Kx - y)$ is $\nu$-Lipschitz with $\nu = \|K\|^2$.
- $\operatorname{prox}_{\gamma\beta\|\cdot\|_1}$ is the soft-thresholding: $\big(\operatorname{prox}_{\gamma\beta\|\cdot\|_1}(v)\big)^{(n)} = \operatorname{sign}(v^{(n)}) \max\big(|v^{(n)}| - \gamma\beta, 0\big)$.

Remark: $0$ is a solution iff $0 \in \partial\big(f_1 + f_2\big)(0)$, i.e. $K^\top y \in \beta\,[-1, 1]^N$, i.e. $\beta \ge \|K^\top y\|_\infty$. So we only look at $\beta < \|K^\top y\|_\infty$.

#### Q3. Restored signal (β = 10⁻²)

![](out/sparse_reconstruction.png)

Careful: for $\beta = 10^{-2}$ the algorithm **has not converged** after 50 000 iterations (see Q5), so this curve is an intermediate iterate $x_n$, not the solution $\hat{x}$ of the problem.

#### Q4. Normalized quadratic error

For $\beta = 10^{-2}$, after 50 000 iterations (not converged): $\boxed{E(x_n, x) = 0.292}$

#### Q5. Choice of β

24 values of $\beta$ between $10^{-3}$ and $\|K^\top y\|_\infty = 4.08$. The forward-backward algorithm converges **very slowly** here: only for the largest $\beta$ does it converge within 50 000 iterations (circles on the figure; crosses = not converged).

![](out/sparse_error_vs_beta.png)

The crosses have a small error only because the algorithm was stopped early (stopping early acts as an extra regularization): these vectors are **not** solutions of the problem, so we do not use them to choose $\beta$. Among the converged values: $\boxed{\beta = 2.88, \quad E(\hat{x}, x) = 1.285}$

![](out/sparse_best_reconstruction.png)

The converged solution is a single spike, with an error $> 1$ (worse than $\hat{x} = 0$): the $\ell_1$ prior is not adapted here, since $x$ is made of two wide peaks and not of a few spikes.

---

### Conclusion

| Regularization | Best β | $E(\hat{x}, x)$ |
|---|---|---|
| Smoothness | 22.1 | 0.464 |
| Smoothness + constraints | 0.886 | **0.147** |
| Sparsity | 2.88 | 1.285 |

![](out/comparison.png)

- **Smoothness**: simple closed form, but the peaks are flattened and $\hat{x}$ has negative values.
- **Smoothness + constraints**: the best reconstruction. Adding the constraints (prior information on the range of $x$) removes the negative values and keeps the two peaks.
- **Sparsity**: not adapted. The true $x$ is made of two wide peaks, not of a few spikes, so the $\ell_1$ prior concentrates the mass on one or two points.
