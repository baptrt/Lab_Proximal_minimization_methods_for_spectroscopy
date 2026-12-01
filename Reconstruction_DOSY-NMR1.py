import numpy as np 
import matplotlib.pyplot as plt

def read_data(filename : str) -> np.ndarray:
    data = np.loadtxt(filename)
    return data

# Q2. Create a time vector T usinf exponential sampling strategy

def create_time_vector(T_min : float = 1, T_max : float = 1000, num_points : int = 200) -> np.ndarray:
    T = np.zeros(num_points)
    for n in range(num_points):
        T[n] = T_min*np.exp(-n*np.log(T_max/T_min)/(num_points-1))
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

# Q6. Simuate data according to model (2)

def simulate_data(K : np.ndarray, x : np.ndarray, noise_std : float) -> np.ndarray:
    y = K @ x
    noise = np.random.normal(0, noise_std, size=y.shape)
    y += noise
    return y

y = simulate_data(K, x, noise_std=0.01*(K@x))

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