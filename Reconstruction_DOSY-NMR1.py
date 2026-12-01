import numpy as np 
import matplotlib.pyplot as plt

def read_data(filename : str) -> np.ndarray:
    data = np.loadtxt(filename)
    return data

def create_time_vector(T_min : float = 1, T_max : float = 1000, num_points : int = 200) -> np.ndarray:
    T = np.zeros(num_points)
    for n in range(num_points):
        T[n] = T_min*np.exp(-(n-1)*np.log(T_max/T_min)/(num_points-1))
    return T

# Plot x fucntion of T with log scale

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
    plt.show()
    save_path = 'out/x_function_of_T.png'
    plt.savefig(save_path)
