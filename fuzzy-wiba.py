import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Lectura de la matriz E ---
# Suponemos CSV con columnas: A1_C1, A1_C2,... An_Cm, cada fila es una alternativa
E_df = pd.read_csv('E_matrix.csv', index_col=0)
alternatives = E_df.index.tolist()
n_alt, n_crit = E_df.shape

# Convertir a numpy
E = E_df.values

# --- Parámetros WIBA original ---
# Generar intervalos fijos
E_minus = E - 0  # si ya están dados como [e-, e+], ajustar aquí
E_plus  = E + 0

# Criterios ya ordenados: columna 0 = más importante, etc.

# --- Función para obtener intervalos WIBA clásico ---
def wiba_intervals(e_min, e_max):
    """Retorna (smin, smax) de cada alternativa según WIBA original"""
    m, n = e_min.shape
    s_min = np.zeros(m)
    s_max = np.zeros(m)
    for i in range(m):
        s_min[i] = min([np.mean(e_min[i,:k+1]) for k in range(n)])
        s_max[i] = max([np.mean(e_max[i,:k+1]) for k in range(n)])
    return s_min, s_max

# --- Función de posibilidad según actitud ---
def possibility_degree(s_min_i, s_max_i, s_min_r, s_max_r, attitude='neutral'):
    if attitude=='neutral':
        num = s_max_i - s_min_r
        denom = (s_max_i - s_min_i) + (s_max_r - s_min_r)
        return np.clip(num/denom,0,1)
    elif attitude=='pessimistic':
        num = np.log(s_max_i) - np.log(s_min_r)
        denom = (np.log(s_max_i) - np.log(s_min_i)) + (np.log(s_max_r) - np.log(s_min_r))
        return np.clip(num/denom,0,1)
    elif attitude=='optimistic':
        num = s_max_i*np.sqrt(s_max_i) - s_min_r*np.sqrt(s_min_r)
        denom = (s_max_i*np.sqrt(s_max_i) - s_min_i*np.sqrt(s_min_i)) + (s_max_r*np.sqrt(s_max_r) - s_min_r*np.sqrt(s_min_r))
        return np.clip(num/denom,0,1)
    else:
        raise ValueError('Attitude must be neutral, pessimistic, optimistic')

# --- Calcular rankings WIBA clásico ---
s_min, s_max = wiba_intervals(E_minus, E_plus)
r_index = np.argmax(s_min)  # referencia endógena
rankings_wiba = {}
for attitude in ['neutral','pessimistic','optimistic']:
    P = [possibility_degree(s_min[i], s_max[i], s_min[r_index], s_max[r_index], attitude) for i in range(n_alt)]
    rankings_wiba[attitude] = np.argsort(P)[::-1]  # descendente

# --- Plot WIBA original intervals ---
plt.figure(figsize=(8,5))
y_pos = np.arange(n_alt)
for i in range(n_alt):
    plt.plot([s_min[i], s_max[i]], [y_pos[i], y_pos[i]], marker='o')
plt.yticks(y_pos, alternatives)
plt.title('WIBA Original Interval Scores')
plt.xlabel('Score')
plt.ylabel('Alternative')
plt.show()

# --- Fuzzy-WIBA ---
def fuzzy_alpha_cut(e_min, e_mid, e_max, alpha):
    """Intervalo alpha-cut triangular"""
    lower = e_min + alpha*(e_mid - e_min)
    upper = e_max - alpha*(e_max - e_mid)
    return lower, upper

alpha_levels = [0.0, 0.5, 1.0]
rankings_fuzzy = {}
for alpha in alpha_levels:
    E_alpha_min, E_alpha_max = fuzzy_alpha_cut(E_minus, (E_minus+E_plus)/2, E_plus, alpha)
    s_min_f, s_max_f = wiba_intervals(E_alpha_min, E_alpha_max)
    # Usamos midpoint para ranking global
    midpoint = (s_min_f + s_max_f)/2
    width = s_max_f - s_min_f
    rankings_fuzzy[alpha] = np.argsort(midpoint)[::-1]

# --- Ejemplo de gráficos de intervalos para alpha dado ---
plt.figure(figsize=(8,5))
y_pos = np.arange(n_alt)
for i in range(n_alt):
    plt.plot([s_min_f[i], s_max_f[i]], [y_pos[i], y_pos[i]], marker='o')
plt.yticks(y_pos, alternatives)
plt.title(f'Fuzzy-WIBA intervals at alpha={alpha_levels[1]}')
plt.xlabel('Score')
plt.ylabel('Alternative')
plt.show()