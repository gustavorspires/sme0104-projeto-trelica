"""
SME0104 - Cálculo Numérico
Projeto #2 - Treliça de 13 barras
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch
import time
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. GEOMETRIA DA TRELIÇA
# =============================================================================
# A treliça tem 13 barras e 8 nós (estimativa com base na figura 2).
# Barras 1-7: mesmo comprimento, ângulo alpha = 30° entre elas
# Barras 8-13: mesmo comprimento (diagonais superiores)
#
# Interpretação da figura:
#   Nós da base: 1 (esq. fixo), 7 (dir. fixo), e central na base onde F é aplicado
#   Nós do topo: formam a parte superior da treliça
#
# Numeração dos nós (0-indexado internamente):
#   0 = nó 1 (apoio esquerdo, fixo em x e y)
#   1 = nó central inferior (onde F é aplicado, livre)
#   2 = nó 7 (apoio direito, fixo em x e y)
#   3 = nó 2 (inferior esquerdo intermediário)
#   4 = nó 3 (intermediário esquerdo)
#   5 = nó 4 (intermediário esquerdo superior)
#   6 = nó 5 (intermediário direito superior)
#   7 = nó 6 (intermediário direito)
#   8 = nó 8 (superior esquerdo)
#   9 = nó 9 (superior intermediário-esquerdo)
#   10 = nó 10 (topo esquerdo)
#   11 = nó 11 (topo direito)
#   12 = nó 12 (superior intermediário-direito)
#   13 = nó 13 (superior direito)
#
# Baseado na figura: a estrutura tem simetria e ângulo alpha=30°

alpha = np.radians(30)  # ângulo das barras 1-7 com o eixo x

# Comprimento das barras 1-7
L1 = 2.0  # metros (dado na figura: "2m" está indicado)

# Posição dos nós (em metros)
# O nó central (onde F é aplicado) está na origem
# Barras 1-7 saem do centro com ângulo de 30° entre si
# Ângulos das barras 1-7 (simetricamente distribuídas):
# Barra 1: aponta para esquerda-baixo (nó 0, apoio esq)
# Barra 7: aponta para direita (nó 2, apoio dir)
# Barras 2-6: nós intermediários ao redor do centro

# Ângulos de cada barra 1-7 a partir do nó central (sentido anti-horário do eixo +x)
# Barra 7 (eixo x+): 0°
# Barra 6: 30°
# Barra 5: 60°
# Barra 4: 90°
# Barra 3: 120°
# Barra 2: 150°
# Barra 1: 180° (eixo x-)

angles_rad = [np.pi + i * alpha for i in range(7)]  # barras 1 a 7 (da esq para dir)
# Reordenando: barra 1=180°, 2=150°, 3=120°, 4=90°, 5=60°, 6=30°, 7=0°

# Nó central = nó índice 7 (0-indexado), onde F é aplicado
# Nós externos das barras 1-7: índices 0-6

node_coords = np.zeros((14, 2))

# Nó central (onde F é aplicado)
center = np.array([0.0, 0.0])
node_coords[7] = center  # nó central (F aplicado aqui)

# Nós externos das barras 1-7
for i in range(7):
    angle = np.pi - i * alpha  # barra 1=180°, 2=150°, ..., 7=0°
    node_coords[i] = center + L1 * np.array([np.cos(angle), np.sin(angle)])

# Barras 8-13 conectam os nós externos entre si (as 6 conexões externas)
# L2 = distância entre nós externos consecutivos
# Para barras com ângulo de 30° entre si e comprimento L1:
# L2 = 2*L1*sin(alpha/2) = 2*L1*sin(15°)
L2 = 2 * L1 * np.sin(alpha / 2)

# As barras 8-13 conectam: (0,1), (1,2), (2,3), (3,4), (4,5), (5,6)
# (nós externos consecutivos)

# Número total de nós: 8 (7 externos + 1 central)
n_nodes = 8
node_coords = node_coords[:8]  # usar apenas 8 nós

# Redefine: índices 0-6 são externos, índice 7 é central
# Conectividade das barras:
# Barras 1-7: conectam nó central (7) a cada nó externo (0 a 6)
# Barras 8-13: conectam nós externos consecutivos (0-1, 1-2, 2-3, 3-4, 4-5, 5-6)

connectivity = []
# Barras 1-7 (central para externos)
for i in range(7):
    connectivity.append((7, i))  # nó central -> nó externo i

# Barras 8-13 (externos consecutivos)
for i in range(6):
    connectivity.append((i, i+1))

connectivity = np.array(connectivity)  # shape (13, 2)

print("=== GEOMETRIA DA TRELIÇA ===")
print(f"Número de nós: {n_nodes}")
print(f"Número de barras: {len(connectivity)}")
print(f"Comprimento barras 1-7 (L1): {L1:.4f} m")
print(f"Comprimento barras 8-13 (L2): {L2:.4f} m")
print("\nCoordenadas dos nós:")
for i, (x, y) in enumerate(node_coords):
    print(f"  Nó {i+1}: ({x:.4f}, {y:.4f})")

print("\nConectividade das barras:")
for e, (n1, n2) in enumerate(connectivity):
    print(f"  Barra {e+1}: nó {n1+1} -> nó {n2+1}")


# =============================================================================
# 2. PROPRIEDADES DO MATERIAL
# =============================================================================
E = 200e9   # Módulo de Young (Pa) = 200 GPa
A = 1e-4    # Área da seção transversal (m²)
EA = E * A  # = 2e7 Pa·m²

print(f"\nMódulo de Young E = {E:.2e} Pa")
print(f"Área A = {A:.2e} m²")
print(f"EA = {EA:.2e} N")


# =============================================================================
# 3. FUNÇÕES DE MONTAGEM (ASSEMBLY)
# =============================================================================

def compute_element_properties(coords, conn):
    """Calcula comprimento e cossenos diretores de cada elemento."""
    n_elem = len(conn)
    lengths = np.zeros(n_elem)
    lx = np.zeros(n_elem)
    ly = np.zeros(n_elem)
    for e, (n1, n2) in enumerate(conn):
        dx = coords[n2, 0] - coords[n1, 0]
        dy = coords[n2, 1] - coords[n1, 1]
        h = np.sqrt(dx**2 + dy**2)
        lengths[e] = h
        lx[e] = dx / h
        ly[e] = dy / h
    return lengths, lx, ly


def element_stiffness(EA, h, lx_e, ly_e):
    """Monta a matriz de rigidez local 4x4 de um elemento de barra."""
    c = lx_e
    s = ly_e
    k = (EA / h) * np.array([
        [ c*c,  c*s, -c*c, -c*s],
        [ c*s,  s*s, -c*s, -s*s],
        [-c*c, -c*s,  c*c,  c*s],
        [-c*s, -s*s,  c*s,  s*s]
    ])
    return k


def assemble_global_stiffness(n_nodes, connectivity, coords, EA):
    """Monta a matriz de rigidez global K (2n x 2n) por assembly."""
    n_dof = 2 * n_nodes
    K = np.zeros((n_dof, n_dof))
    lengths, lx_arr, ly_arr = compute_element_properties(coords, connectivity)

    for e, (n1, n2) in enumerate(connectivity):
        ke = element_stiffness(EA, lengths[e], lx_arr[e], ly_arr[e])
        # DOFs globais do elemento: [2*n1, 2*n1+1, 2*n2, 2*n2+1]
        dofs = [2*n1, 2*n1+1, 2*n2, 2*n2+1]
        for i_local, i_global in enumerate(dofs):
            for j_local, j_global in enumerate(dofs):
                K[i_global, j_global] += ke[i_local, j_local]
    return K


def apply_boundary_conditions(K, f, fixed_dofs):
    """Remove os DOFs fixos e retorna sistema reduzido."""
    n_dof = K.shape[0]
    all_dofs = np.arange(n_dof)
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs)
    K_free = K[np.ix_(free_dofs, free_dofs)]
    f_free = f[free_dofs]
    return K_free, f_free, free_dofs


# Condições de contorno:
# Nó 0 (apoio esquerdo): fixo em x e y -> DOFs 0 e 1
# Nó 2 (apoio direito): fixo em x e y -> DOFs 4 e 5
# Ajuste conforme a figura: nós 0 e 6 são apoios (extremos)
fixed_dofs = np.array([0, 1, 12, 13])  # nós 0 e 6 fixos (x e y)
# nó 0: DOFs 0,1 | nó 6: DOFs 12,13

# Força aplicada no nó central (nó 7, índice 7)
# DOFs do nó 7: 14 e 15 -> componentes x e y
# A força F é aplicada para baixo (y negativo)
# DOF y do nó central: 2*7 + 1 = 15

def build_force_vector(n_nodes, F_magnitude):
    """Monta o vetor de forças externas."""
    f = np.zeros(2 * n_nodes)
    # Força F para baixo no nó central (nó 7, índice 7)
    f[2*7 + 1] = -F_magnitude  # componente y negativa (para baixo)
    return f


# Montagem da matriz K global
K_global = assemble_global_stiffness(n_nodes, connectivity, node_coords, EA)

print("\n=== MATRIZ DE RIGIDEZ GLOBAL K ===")
print(f"Dimensão: {K_global.shape}")
print("(EA fatorado fora)")

# Sistema reduzido para F=1000 N (beta=1)
F_test = 1000.0
f_test = build_force_vector(n_nodes, F_test)
K_free, f_free, free_dofs = apply_boundary_conditions(K_global, f_test, fixed_dofs)

print(f"\nDOFs fixos: {fixed_dofs} -> nós {fixed_dofs//2 + 1}")
print(f"DOFs livres: {free_dofs}")
print(f"Dimensão do sistema reduzido: {K_free.shape}")

# Verifica se o sistema pode ser resolvido
det_K = np.linalg.det(K_free)
cond_K = np.linalg.cond(K_free)
print(f"\nDet(K_free) = {det_K:.4e}")
print(f"Cond(K_free) = {cond_K:.4e}")
if abs(det_K) > 1e-10:
    print("✓ Sistema pode ser resolvido (K_free inversível)")
else:
    print("✗ Sistema singular! Verificar condições de contorno.")


# =============================================================================
# 4. MÉTODOS NUMÉRICOS DE SOLUÇÃO
# =============================================================================

def gauss_elimination(A, b):
    """Eliminação de Gauss com pivotamento parcial."""
    n = len(b)
    Ab = np.hstack([A.copy().astype(float), b.copy().reshape(-1,1).astype(float)])
    ops = 0

    for col in range(n):
        # Pivotamento parcial
        max_row = col + np.argmax(abs(Ab[col:, col]))
        Ab[[col, max_row]] = Ab[[max_row, col]]

        pivot = Ab[col, col]
        if abs(pivot) < 1e-14:
            raise ValueError("Matriz singular!")

        # Eliminação
        for row in range(col+1, n):
            factor = Ab[row, col] / pivot
            Ab[row, col:] -= factor * Ab[col, col:]
            ops += 2*(n - col)

    # Substituição retroativa
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = Ab[i, n]
        for j in range(i+1, n):
            x[i] -= Ab[i, j] * x[j]
            ops += 2
        x[i] /= Ab[i, i]
        ops += 1

    return x, ops, 1  # 1 "iteração" (método direto)


def lu_factorization(A, b):
    """Fatoração LU com pivotamento parcial."""
    n = len(b)
    A = A.copy().astype(float)
    b = b.copy().astype(float)
    ops = 0

    # Fatoração LU
    perm = np.arange(n)
    L = np.eye(n)
    U = A.copy()

    for k in range(n-1):
        # Pivotamento
        max_row = k + np.argmax(abs(U[k:, k]))
        U[[k, max_row]] = U[[max_row, k]]
        L[[k, max_row], :k] = L[[max_row, k], :k]
        perm[[k, max_row]] = perm[[max_row, k]]

        for i in range(k+1, n):
            if abs(U[k, k]) < 1e-14:
                raise ValueError("Matriz singular!")
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
            ops += 2*(n - k)

    # Resolve Ly = Pb (substituição progressiva)
    b_perm = b[perm]
    y = np.zeros(n)
    for i in range(n):
        y[i] = b_perm[i] - np.dot(L[i, :i], y[:i])
        ops += 2*i

    # Resolve Ux = y (substituição retroativa)
    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1:], x[i+1:])) / U[i, i]
        ops += 2*(n - i - 1) + 1

    return x, ops, 1


def jacobi(A, b, tol=1e-8, max_iter=10000):
    """Método de Jacobi."""
    n = len(b)
    A = A.astype(float)
    b = b.astype(float)
    x = np.zeros(n)
    ops = 0

    for it in range(max_iter):
        x_new = np.zeros(n)
        for i in range(n):
            s = 0.0
            for j in range(n):
                if j != i:
                    s += A[i, j] * x[j]
                    ops += 2
            x_new[i] = (b[i] - s) / A[i, i]
            ops += 2

        # Critério de parada: norma relativa
        norm_diff = np.linalg.norm(x_new - x)
        norm_x = np.linalg.norm(x_new)
        if norm_x > 1e-14:
            rel_err = norm_diff / norm_x
        else:
            rel_err = norm_diff

        x = x_new.copy()
        if rel_err < tol:
            return x, ops, it + 1

    print(f"  ⚠ Jacobi não convergiu em {max_iter} iterações")
    return x, ops, max_iter


def gauss_seidel(A, b, tol=1e-8, max_iter=10000):
    """Método de Gauss-Seidel."""
    n = len(b)
    A = A.astype(float)
    b = b.astype(float)
    x = np.zeros(n)
    ops = 0

    for it in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            s = 0.0
            for j in range(n):
                if j != i:
                    s += A[i, j] * x[j]  # usa x já atualizado
                    ops += 2
            x[i] = (b[i] - s) / A[i, i]
            ops += 2

        norm_diff = np.linalg.norm(x - x_old)
        norm_x = np.linalg.norm(x)
        if norm_x > 1e-14:
            rel_err = norm_diff / norm_x
        else:
            rel_err = norm_diff

        if rel_err < tol:
            return x, ops, it + 1

    print(f"  ⚠ Gauss-Seidel não convergiu em {max_iter} iterações")
    return x, ops, max_iter


def check_convergence_criteria(K):
    """Verifica critérios de convergência para Jacobi e Gauss-Seidel."""
    n = K.shape[0]
    # Critério suficiente: diagonal estritamente dominante
    dominant = True
    for i in range(n):
        diag = abs(K[i, i])
        off_sum = sum(abs(K[i, j]) for j in range(n) if j != i)
        if diag <= off_sum:
            dominant = False
            break

    # Raio espectral da matriz de iteração de Jacobi
    D = np.diag(np.diag(K))
    D_inv = np.diag(1.0 / np.diag(K))
    B_jacobi = -D_inv @ (K - D)
    rho_jacobi = max(abs(np.linalg.eigvals(B_jacobi)))

    # Raio espectral de Gauss-Seidel
    L_mat = np.tril(K, -1)
    U_mat = np.triu(K, 1)
    DL_inv = np.linalg.inv(D + L_mat)
    B_gs = -DL_inv @ U_mat
    rho_gs = max(abs(np.linalg.eigvals(B_gs)))

    print("\n=== CRITÉRIOS DE CONVERGÊNCIA ===")
    print(f"Diagonal estritamente dominante: {'✓ Sim' if dominant else '✗ Não'}")
    print(f"Raio espectral Jacobi ρ(B_J)    = {rho_jacobi:.6f} {'✓ < 1 (converge)' if rho_jacobi < 1 else '✗ ≥ 1 (diverge)'}")
    print(f"Raio espectral Gauss-Seidel ρ(B_GS) = {rho_gs:.6f} {'✓ < 1 (converge)' if rho_gs < 1 else '✗ ≥ 1 (diverge)'}")

    return dominant, rho_jacobi, rho_gs


# Verificar convergência
dom, rho_j, rho_gs_val = check_convergence_criteria(K_free)


# =============================================================================
# 5. SOLUÇÃO PARA β = 1 a 100
# =============================================================================

betas = np.arange(1, 101)
results = {
    'gauss':    {'u_free': [], 'u_max': [], 'ops': [], 'iters': [], 'time': []},
    'lu':       {'u_free': [], 'u_max': [], 'ops': [], 'iters': [], 'time': []},
    'jacobi':   {'u_free': [], 'u_max': [], 'ops': [], 'iters': [], 'time': []},
    'gs':       {'u_free': [], 'u_max': [], 'ops': [], 'iters': [], 'time': []},
}

print("\n=== RESOLVENDO PARA β = 1 a 100 ===")

for beta in betas:
    F_mag = 1000.0 * beta
    f_vec = build_force_vector(n_nodes, F_mag)
    _, f_free_b, _ = apply_boundary_conditions(K_global, f_vec, fixed_dofs)

    for method_name, solver in [
        ('gauss', gauss_elimination),
        ('lu', lu_factorization),
        ('jacobi', jacobi),
        ('gs', gauss_seidel)
    ]:
        t0 = time.perf_counter()
        try:
            u_sol, ops, iters = solver(K_free.copy(), f_free_b.copy())
        except Exception as ex:
            print(f"  Erro em {method_name}, β={beta}: {ex}")
            u_sol = np.zeros(len(f_free_b))
            ops, iters = 0, 0
        t1 = time.perf_counter()

        u_max = np.max(np.abs(u_sol))
        results[method_name]['u_free'].append(u_sol)
        results[method_name]['u_max'].append(u_max)
        results[method_name]['ops'].append(ops)
        results[method_name]['iters'].append(iters)
        results[method_name]['time'].append(t1 - t0)

print("✓ Solução concluída para todos os valores de β!")

# Verificação cruzada (β=1)
print("\n=== VERIFICAÇÃO (β=1) ===")
u_ref = np.linalg.solve(K_free, f_free)
print(f"NumPy (referência): u_free = {u_ref}")
for name in results:
    u_sol = results[name]['u_free'][0]
    err = np.linalg.norm(u_sol - u_ref) / (np.linalg.norm(u_ref) + 1e-14)
    print(f"{name:12s}: erro relativo = {err:.2e}")


# =============================================================================
# 6. RECONSTRUÇÃO DO VETOR DESLOCAMENTO GLOBAL
# =============================================================================

def reconstruct_global_displacement(n_nodes, free_dofs, u_free):
    """Reconstrói o vetor de deslocamento global (com zeros nos DOFs fixos)."""
    u_global = np.zeros(2 * n_nodes)
    u_global[free_dofs] = u_free
    return u_global


# =============================================================================
# 7. VISUALIZAÇÕES
# =============================================================================

colors = {
    'gauss':  '#E74C3C',
    'lu':     '#3498DB',
    'jacobi': '#2ECC71',
    'gs':     '#F39C12',
}
labels = {
    'gauss':  'Eliminação de Gauss',
    'lu':     'Fatoração LU',
    'jacobi': 'Jacobi',
    'gs':     'Gauss-Seidel',
}

# ---- Figura 1: Deslocamento máximo vs F ----
fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.set_facecolor('#0D1117')
fig1.patch.set_facecolor('#0D1117')

F_values = 1000 * betas
for name in results:
    ax1.plot(F_values, [v * 1000 for v in results[name]['u_max']],
             label=labels[name], color=colors[name], linewidth=2.5, alpha=0.9)

ax1.set_xlabel('Força F (N)', color='white', fontsize=13)
ax1.set_ylabel('Deslocamento máximo |u|_max (mm)', color='white', fontsize=13)
ax1.set_title('Deslocamento Máximo vs Força Aplicada', color='white', fontsize=15, fontweight='bold')
ax1.legend(facecolor='#1A1F2E', edgecolor='gray', labelcolor='white', fontsize=11)
ax1.tick_params(colors='white')
for spine in ax1.spines.values():
    spine.set_edgecolor('#333')
ax1.grid(True, color='#222', linewidth=0.8)
plt.tight_layout()
plt.savefig('.outputs/grafico_deslocamento_vs_forca.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Gráfico 1 salvo: deslocamento vs força")


# ---- Figura 2: Comparação de operações/tempo ----
fig2, axes = plt.subplots(1, 3, figsize=(15, 5))
fig2.patch.set_facecolor('#0D1117')
for ax in axes:
    ax.set_facecolor('#0D1117')

# Operações (métodos diretos)
ax = axes[0]
names_direct = ['gauss', 'lu']
for name in names_direct:
    ax.plot(betas, results[name]['ops'], color=colors[name], label=labels[name], linewidth=2)
ax.set_title('Nº de Operações (Métodos Diretos)', color='white', fontsize=11)
ax.set_xlabel('β', color='white')
ax.set_ylabel('Operações', color='white')
ax.legend(facecolor='#1A1F2E', edgecolor='gray', labelcolor='white', fontsize=9)
ax.tick_params(colors='white')
ax.grid(True, color='#222')

# Iterações (métodos iterativos)
ax = axes[1]
for name in ['jacobi', 'gs']:
    ax.plot(betas, results[name]['iters'], color=colors[name], label=labels[name], linewidth=2)
ax.set_title('Nº de Iterações (Métodos Iterativos)', color='white', fontsize=11)
ax.set_xlabel('β', color='white')
ax.set_ylabel('Iterações', color='white')
ax.legend(facecolor='#1A1F2E', edgecolor='gray', labelcolor='white', fontsize=9)
ax.tick_params(colors='white')
ax.grid(True, color='#222')

# Tempo computacional
ax = axes[2]
for name in results:
    ax.plot(betas, [t*1000 for t in results[name]['time']],
            color=colors[name], label=labels[name], linewidth=2)
ax.set_title('Tempo Computacional', color='white', fontsize=11)
ax.set_xlabel('β', color='white')
ax.set_ylabel('Tempo (ms)', color='white')
ax.legend(facecolor='#1A1F2E', edgecolor='gray', labelcolor='white', fontsize=9)
ax.tick_params(colors='white')
ax.grid(True, color='#222')

for ax in axes:
    for spine in ax.spines.values():
        spine.set_edgecolor('#333')

plt.suptitle('Análise Comparativa dos Métodos Numéricos', color='white', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('./outputs/grafico_comparativo_metodos.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Gráfico 2 salvo: comparativo de métodos")


# ---- Figura 3: Configuração deformada da treliça ----
def plot_deformed_truss(ax, coords, connectivity, u_global, scale=1.0,
                        title='Treliça', beta=1):
    """Plota treliça original e deformada."""
    ax.set_facecolor('#0D1117')

    # Estrutura original
    for n1, n2 in connectivity:
        x = [coords[n1, 0], coords[n2, 0]]
        y = [coords[n1, 1], coords[n2, 1]]
        ax.plot(x, y, 'w-', linewidth=1.2, alpha=0.3, zorder=1)

    # Estrutura deformada
    coords_def = coords.copy()
    for i in range(len(coords)):
        coords_def[i, 0] += scale * u_global[2*i]
        coords_def[i, 1] += scale * u_global[2*i + 1]

    # Cor das barras baseada em deformação axial
    for n1, n2 in connectivity:
        x = [coords_def[n1, 0], coords_def[n2, 0]]
        y = [coords_def[n1, 1], coords_def[n2, 1]]
        ax.plot(x, y, color='#3498DB', linewidth=2.5, alpha=0.9, zorder=2)

    # Nós
    ax.scatter(coords[:, 0], coords[:, 1], c='white', s=40, zorder=3, alpha=0.4)
    ax.scatter(coords_def[:, 0], coords_def[:, 1], c='#E74C3C', s=60, zorder=4)

    # Apoios
    fixed_nodes = [0, 6]
    for fn in fixed_nodes:
        ax.plot(coords[fn, 0], coords[fn, 1], '^', color='#F39C12',
                markersize=12, zorder=5)

    # Força
    ax.annotate('', xy=(coords[7, 0], coords[7, 1]),
                xytext=(coords[7, 0], coords[7, 1] + 0.4),
                arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=2))

    ax.set_title(title, color='white', fontsize=10)
    ax.tick_params(colors='white')
    ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_edgecolor('#333')


fig3, axes3 = plt.subplots(2, 3, figsize=(15, 10))
fig3.patch.set_facecolor('#0D1117')

scale_factor = 50  # fator de amplificação para visualização
betas_plot = [1, 20, 40, 60, 80, 100]

for idx, beta_p in enumerate(betas_plot):
    ax = axes3[idx // 3][idx % 3]
    u_f = results['gauss']['u_free'][beta_p - 1]
    u_g = reconstruct_global_displacement(n_nodes, free_dofs, u_f)
    F_mag = 1000 * beta_p
    plot_deformed_truss(ax, node_coords, connectivity, u_g,
                       scale=scale_factor,
                       title=f'F = {F_mag/1000:.0f} kN (β={beta_p})',
                       beta=beta_p)

plt.suptitle(f'Configuração Deformada (amplificação ×{scale_factor})',
             color='white', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('./outputs/grafico_deformada.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Gráfico 3 salvo: configuração deformada")


# ---- Figura 4: Influência da tolerância (Jacobi) ----
tolerancias = [1e-3, 1e-5, 1e-8, 1e-10]
f_fixed = build_force_vector(n_nodes, 50000)
_, f_free_fixed, _ = apply_boundary_conditions(K_global, f_fixed, fixed_dofs)
u_exact = np.linalg.solve(K_free, f_free_fixed)

fig4, axes4 = plt.subplots(1, 2, figsize=(12, 5))
fig4.patch.set_facecolor('#0D1117')
for ax in axes4:
    ax.set_facecolor('#0D1117')

tol_results_jacobi = []
tol_results_gs = []
for tol in tolerancias:
    u_j, _, it_j = jacobi(K_free.copy(), f_free_fixed.copy(), tol=tol)
    u_gs, _, it_gs = gauss_seidel(K_free.copy(), f_free_fixed.copy(), tol=tol)
    err_j = np.linalg.norm(u_j - u_exact) / np.linalg.norm(u_exact)
    err_gs = np.linalg.norm(u_gs - u_exact) / np.linalg.norm(u_exact)
    tol_results_jacobi.append((tol, it_j, err_j))
    tol_results_gs.append((tol, it_gs, err_gs))

tols = [r[0] for r in tol_results_jacobi]
iters_j = [r[1] for r in tol_results_jacobi]
iters_gs = [r[1] for r in tol_results_gs]
errs_j = [r[2] for r in tol_results_jacobi]
errs_gs = [r[2] for r in tol_results_gs]

ax = axes4[0]
ax.loglog(tols, iters_j, 'o-', color=colors['jacobi'], label='Jacobi', linewidth=2)
ax.loglog(tols, iters_gs, 's-', color=colors['gs'], label='Gauss-Seidel', linewidth=2)
ax.set_xlabel('Tolerância', color='white')
ax.set_ylabel('Nº de Iterações', color='white')
ax.set_title('Tolerância vs Iterações', color='white')
ax.legend(facecolor='#1A1F2E', edgecolor='gray', labelcolor='white')
ax.tick_params(colors='white')
ax.grid(True, color='#222')
ax.invert_xaxis()

ax = axes4[1]
ax.loglog(tols, errs_j, 'o-', color=colors['jacobi'], label='Jacobi', linewidth=2)
ax.loglog(tols, errs_gs, 's-', color=colors['gs'], label='Gauss-Seidel', linewidth=2)
ax.set_xlabel('Tolerância', color='white')
ax.set_ylabel('Erro Relativo vs Solução Exata', color='white')
ax.set_title('Tolerância vs Erro', color='white')
ax.legend(facecolor='#1A1F2E', edgecolor='gray', labelcolor='white')
ax.tick_params(colors='white')
ax.grid(True, color='#222')
ax.invert_xaxis()

for ax in axes4:
    for spine in ax.spines.values():
        spine.set_edgecolor('#333')

plt.suptitle('Influência da Tolerância nos Métodos Iterativos',
             color='white', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('./outputs/grafico_tolerancia.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Gráfico 4 salvo: influência da tolerância")


# ---- Animação: treliça deformada variando β ----
print("\nGerando animação...")
fig_anim, ax_anim = plt.subplots(figsize=(8, 6))
fig_anim.patch.set_facecolor('#0D1117')

def get_truss_lines(coords, u_global, scale):
    lines = []
    for n1, n2 in connectivity:
        x1 = coords[n1, 0] + scale * u_global[2*n1]
        y1 = coords[n1, 1] + scale * u_global[2*n1 + 1]
        x2 = coords[n2, 0] + scale * u_global[2*n2]
        y2 = coords[n2, 1] + scale * u_global[2*n2 + 1]
        lines.append(([x1, x2], [y1, y2]))
    return lines

def animate(frame):
    ax_anim.clear()
    ax_anim.set_facecolor('#0D1117')
    beta_f = betas[frame]
    u_f = results['gauss']['u_free'][frame]
    u_g = reconstruct_global_displacement(n_nodes, free_dofs, u_f)
    scale_f = 50

    # Original (fantasma)
    for n1, n2 in connectivity:
        ax_anim.plot([node_coords[n1,0], node_coords[n2,0]],
                     [node_coords[n1,1], node_coords[n2,1]],
                     'w-', linewidth=1, alpha=0.2)

    # Deformada
    lines = get_truss_lines(node_coords, u_g, scale_f)
    cmap = plt.cm.coolwarm
    for idx, ((x, y), (n1, n2)) in enumerate(zip(lines, connectivity)):
        frac = idx / len(connectivity)
        ax_anim.plot(x, y, color=cmap(frac), linewidth=2.5)

    # Nós
    for i in range(n_nodes):
        xd = node_coords[i, 0] + scale_f * u_g[2*i]
        yd = node_coords[i, 1] + scale_f * u_g[2*i + 1]
        ax_anim.scatter(xd, yd, c='#E74C3C', s=50, zorder=5)

    # Apoios
    for fn in [0, 6]:
        ax_anim.plot(node_coords[fn,0], node_coords[fn,1],
                     '^', color='#F39C12', markersize=12, zorder=6)

    F_mag = 1000 * beta_f
    u_max_mm = results['gauss']['u_max'][frame] * 1000
    ax_anim.set_title(
        f'F = {F_mag/1000:.0f} kN (β={beta_f}) | u_max = {u_max_mm:.4f} mm',
        color='white', fontsize=12)
    ax_anim.set_aspect('equal')
    ax_anim.tick_params(colors='white')
    for spine in ax_anim.spines.values():
        spine.set_edgecolor('#333')

    # Barra de progresso
    ax_anim.text(0.02, 0.98, f'β = {beta_f}/100',
                 transform=ax_anim.transAxes, color='white',
                 fontsize=10, va='top')

ani = animation.FuncAnimation(fig_anim, animate, frames=len(betas),
                              interval=80, blit=False)
ani.save('./outputs/animacao_trelica.gif',
         writer='pillow', fps=12, dpi=100)
plt.close()
print("✓ Animação salva: animacao_trelica.gif")


# =============================================================================
# 8. TABELA RESUMO
# =============================================================================
print("\n" + "="*60)
print("RESUMO FINAL (médias sobre β=1..100)")
print("="*60)
print(f"{'Método':<20} {'Ops médias':>12} {'Iters médias':>14} {'Tempo médio (ms)':>18}")
print("-"*60)
for name in results:
    avg_ops   = np.mean(results[name]['ops'])
    avg_iters = np.mean(results[name]['iters'])
    avg_time  = np.mean(results[name]['time']) * 1000
    print(f"{labels[name]:<20} {avg_ops:>12.0f} {avg_iters:>14.1f} {avg_time:>18.4f}")

print("\n✓ Projeto concluído! Arquivos gerados em outputs/")
