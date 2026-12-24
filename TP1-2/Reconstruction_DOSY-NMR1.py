import numpy as np 
import matplotlib.pyplot as plt

np.random.seed(0)

# Part 2 - Generation of synthetic data

def read_data(filename : str) -> np.ndarray:
    data = np.loadtxt(filename)
    return data

# Q2. Create a time vector T usinf exponential sampling strategy

def create_time_vector(T_min : float = 1, T_max : float = 1000, num_points : int = 200) -> np.ndarray:
    T = np.zeros(num_points)
    for n in range(num_points):
        T[n] = T_min*np.exp(-n*np.log(T_min/T_max)/(num_points-1))
    return T

# Q3. Plot x function of T with log scale

x = read_data('data/x.txt')
T_max = 1000
T_min = 1

T = create_time_vector(T_min, T_max, 200)

if __name__ == "__main__":
    plt.figure()
    plt.semilogx(T, x)
    plt.xlabel('T')
    plt.ylabel('x')
    plt.title('x function of T with log scale')
    plt.grid()
    
    save_path1 = 'out/x_function_of_T.png'
    plt.savefig(save_path1)
    
    plt.show()

# Q4. Create a time vector t using a regular sampling strategy

def create_regular_time_vector(t_min : float = 0, t_max : float = 1.5, num_points : int = 50) -> np.ndarray:
    t = np.zeros(num_points)
    for m in range(num_points):
        t[m] = t_min + (m / (num_points - 1)) * (t_max - t_min)
    return t


# Q5. Construct matrix K 

def construct_matrix_K(T : np.ndarray, t : np.ndarray) -> np.ndarray:
    K = np.zeros((len(t), len(T)))
    for n in range(len(T)):
        for m in range(len(t)):
            K[m, n] = np.exp(-T[n] * t[m])
    return K

K = construct_matrix_K(T, create_regular_time_vector())

# Q6. Simulate data according to model (2)

def simulate_data(K : np.ndarray, x : np.ndarray, noise_std : float) -> np.ndarray:
    y = K @ x
    noise = np.random.normal(0, noise_std, size=y.shape)
    y += noise
    return y

y = simulate_data(K, x, noise_std=0.01*(K@x)[0])

# Q7. Display noisy data y as a function of t with log scale
if __name__ == "__main__":
    t = create_regular_time_vector()
    plt.figure()
    plt.semilogx(t, y)
    plt.xlabel('t')
    plt.ylabel('y')
    plt.title('y function of t with log scale')
    plt.grid()
    
    save_path2 = 'out/y_function_of_t.png'
    plt.savefig(save_path2)
    
    plt.show()


# Part 3 - Comparison of regularization strategies
# (the mathematical answers are in reponses.md)

# Q4. Normalized quadratic error

def normalized_error(x_hat : np.ndarray, x : np.ndarray) -> float:
    return np.sum((x_hat - x)**2) / np.sum(x**2)

def plot_reconstruction(x_hat : np.ndarray, title : str, save_path : str) -> None:
    plt.figure()
    plt.semilogx(T, x, label='original x')
    plt.semilogx(T, x_hat, '--', label='restored x_hat')
    plt.xlabel('T')
    plt.ylabel('x')
    plt.title(title)
    plt.legend()
    plt.grid()
    plt.savefig(save_path)
    plt.show()

def plot_error_vs_beta(betas : np.ndarray, errors : list, title : str, save_path : str) -> None:
    plt.figure()
    plt.loglog(betas, errors, 'o-')
    plt.xlabel('beta')
    plt.ylabel('E(x_hat, x)')
    plt.title(title)
    plt.grid()
    plt.savefig(save_path)
    plt.show()


# 1. Smoothness prior

def construct_matrix_D(N : int) -> np.ndarray:
    D = np.eye(N)
    for n in range(N):
        D[n, n - 1] = -1
    return D

N = len(T)
D = construct_matrix_D(N)

def solve_smoothness(beta : float) -> np.ndarray:
    return np.linalg.solve(K.T @ K + beta * D.T @ D, K.T @ y)

x_smooth = solve_smoothness(1)

if __name__ == "__main__":
    print('Smoothness prior, beta = 1 : E =', normalized_error(x_smooth, x))
    plot_reconstruction(x_smooth, 'Smoothness prior (beta = 1)', 'out/smooth_reconstruction.png')

betas_smooth = np.logspace(-3, 4, 30)
errors_smooth = []
for beta in betas_smooth:
    errors_smooth.append(normalized_error(solve_smoothness(beta), x))

beta_smooth = betas_smooth[np.argmin(errors_smooth)]
x_smooth = solve_smoothness(beta_smooth)

if __name__ == "__main__":
    print('Smoothness prior : best beta =', beta_smooth, ', E =', normalized_error(x_smooth, x))
    plot_error_vs_beta(betas_smooth, errors_smooth, 'Smoothness prior : error vs beta', 'out/smooth_error_vs_beta.png')
    plot_reconstruction(x_smooth, f'Smoothness prior (best beta = {beta_smooth:.1e})', 'out/smooth_best_reconstruction.png')


# 2. Smoothness prior + constraints : forward-backward algorithm

x_min = np.min(x)
x_max = np.max(x)

def forward_backward_constrained(beta : float, lambda_n : float = 1, n_iter : int = 200000, tol : float = 1e-8) -> np.ndarray:
    H = K.T @ K + beta * D.T @ D
    Kty = K.T @ y
    nu = np.max(np.linalg.eigvalsh(H))
    gamma = 1.9 / nu

    x_n = np.zeros(N)
    for n in range(n_iter):
        y_n = x_n - gamma * (H @ x_n - Kty)
        p_n = np.clip(y_n, x_min, x_max)
        x_new = x_n + lambda_n * (p_n - x_n)
        if np.linalg.norm(x_new - x_n) <= tol * np.linalg.norm(x_n):
            return x_new
        x_n = x_new
    return x_n

x_constr = forward_backward_constrained(1)

if __name__ == "__main__":
    print('Smoothness + constraints, beta = 1 : E =', normalized_error(x_constr, x))
    plot_reconstruction(x_constr, 'Smoothness + constraints (beta = 1)', 'out/constr_reconstruction.png')

betas_constr = np.logspace(-3, 4, 20)
errors_constr = []
for beta in betas_constr:
    errors_constr.append(normalized_error(forward_backward_constrained(beta), x))

beta_constr = betas_constr[np.argmin(errors_constr)]
x_constr = forward_backward_constrained(beta_constr)

if __name__ == "__main__":
    print('Smoothness + constraints : best beta =', beta_constr, ', E =', normalized_error(x_constr, x))
    plot_error_vs_beta(betas_constr, errors_constr, 'Smoothness + constraints : error vs beta', 'out/constr_error_vs_beta.png')
    plot_reconstruction(x_constr, f'Smoothness + constraints (best beta = {beta_constr:.1e})', 'out/constr_best_reconstruction.png')


# 3. Sparsity prior : forward-backward algorithm

def soft_threshold(v : np.ndarray, threshold : float) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0)

def forward_backward_sparsity(beta : float, lambda_n : float = 1, n_iter : int = 50000, tol : float = 1e-8):
    KtK = K.T @ K
    Kty = K.T @ y
    nu = np.linalg.norm(K, 2)**2
    gamma = 1.9 / nu

    x_n = np.zeros(N)
    for n in range(n_iter):
        y_n = x_n - gamma * (KtK @ x_n - Kty)
        p_n = soft_threshold(y_n, gamma * beta)
        x_new = x_n + lambda_n * (p_n - x_n)
        if np.linalg.norm(x_new - x_n) <= tol * np.linalg.norm(x_n):
            return x_new, True
        x_n = x_new
    return x_n, False

x_sparse, converged = forward_backward_sparsity(1e-2)

if __name__ == "__main__":
    print('Sparsity prior, beta = 1e-2 : E =', normalized_error(x_sparse, x), ', converged :', converged)
    plot_reconstruction(x_sparse, 'Sparsity prior (beta = 1e-2)', 'out/sparse_reconstruction.png')

beta_max_sparse = np.max(np.abs(K.T @ y))
betas_sparse = np.logspace(-3, np.log10(beta_max_sparse), 25)[:-1]
errors_sparse = []
converged_sparse = []
for beta in betas_sparse:
    x_hat, converged = forward_backward_sparsity(beta)
    errors_sparse.append(normalized_error(x_hat, x))
    converged_sparse.append(converged)

errors_sparse = np.array(errors_sparse)
converged_sparse = np.array(converged_sparse)
i_best = np.argmin(np.where(converged_sparse, errors_sparse, np.inf))
beta_sparse = betas_sparse[i_best]
x_sparse, converged = forward_backward_sparsity(beta_sparse)

if __name__ == "__main__":
    print('Sparsity prior : best beta =', beta_sparse, ', E =', normalized_error(x_sparse, x))
    print('Betas for which the algorithm has not converged :', betas_sparse[~converged_sparse])
    plt.figure()
    plt.loglog(betas_sparse[converged_sparse], errors_sparse[converged_sparse], 'o', label='converged')
    plt.loglog(betas_sparse[~converged_sparse], errors_sparse[~converged_sparse], 'x', label='not converged')
    plt.xlabel('beta')
    plt.ylabel('E(x_hat, x)')
    plt.title('Sparsity prior : error vs beta')
    plt.legend()
    plt.grid()
    plt.savefig('out/sparse_error_vs_beta.png')
    plt.show()
    plot_reconstruction(x_sparse, f'Sparsity prior (best beta = {beta_sparse:.1e})', 'out/sparse_best_reconstruction.png')


# Comparison of the three regularizations

if __name__ == "__main__":
    with open('out/results.txt', 'w') as f:
        f.write(f"{'Regularization':<28}{'best beta':>12}{'E(x_hat, x)':>14}\n")
        f.write(f"{'Smoothness':<28}{beta_smooth:>12.2e}{normalized_error(x_smooth, x):>14.4f}\n")
        f.write(f"{'Smoothness + constraints':<28}{beta_constr:>12.2e}{normalized_error(x_constr, x):>14.4f}\n")
        f.write(f"{'Sparsity':<28}{beta_sparse:>12.2e}{normalized_error(x_sparse, x):>14.4f}\n")
    print(open('out/results.txt').read())

    plt.figure()
    plt.semilogx(T, x, 'k', linewidth=2, label='original x')
    plt.semilogx(T, x_smooth, '--', label='smoothness')
    plt.semilogx(T, x_constr, '--', label='smoothness + constraints')
    plt.semilogx(T, x_sparse, '--', label='sparsity')
    plt.xlabel('T')
    plt.ylabel('x')
    plt.title('Comparison of the reconstructions')
    plt.legend()
    plt.grid()
    plt.savefig('out/comparison.png')
    plt.show()
