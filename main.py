import numpy as np
import time
import warnings
from truss import Truss
from solvers import NumericalSolvers
from visualizer import TrussVisualizer

warnings.filterwarnings('ignore')

def main():
    print("=== INICIALIZAÇÃO ===")
    
    # 1. Configurar o Modelo
    truss = Truss(E=200e9, A=1e-4, L1=2.0, alpha_deg=30)
    fixed_dofs = np.array([0, 1, 12, 13]) # Nós 0 e 6 fixos
    
    # Montar matriz global
    K_global = truss.assemble_global_stiffness()
    
    # Avaliar K_free base (F de teste para montar Dofs Livres)
    f_test = truss.build_force_vector(node_index=7, F_magnitude=1000.0)
    K_free, f_free, free_dofs = truss.apply_boundary_conditions(K_global, f_test, fixed_dofs)

    # 2. Verificar Convergência
    dom, rho_j, rho_gs = NumericalSolvers.check_convergence_criteria(K_free)
    print(f"Diagonal dominante: {dom} | Raio Jacobi: {rho_j:.4f} | Raio GS: {rho_gs:.4f}")

    # 3. Preparar Simulação
    betas = np.arange(1, 101)
    results = {
        'gauss':  {'u_free': [], 'u_max': [], 'ops': [], 'iters': [], 'time': []},
        'lu':     {'u_free': [], 'u_max': [], 'ops': [], 'iters': [], 'time': []},
        'jacobi': {'u_free': [], 'u_max': [], 'ops': [], 'iters': [], 'time': []},
        'gs':     {'u_free': [], 'u_max': [], 'ops': [], 'iters': [], 'time': []},
    }

    solvers_map = {
        'gauss': NumericalSolvers.gauss_elimination,
        'lu': NumericalSolvers.lu_factorization,
        'jacobi': NumericalSolvers.jacobi,
        'gs': NumericalSolvers.gauss_seidel
    }

    print("\n=== RESOLVENDO PARA β = 1 a 100 ===")
    for beta in betas:
        F_mag = 1000.0 * beta
        f_vec = truss.build_force_vector(7, F_mag)
        _, f_free_b, _ = truss.apply_boundary_conditions(K_global, f_vec, fixed_dofs)

        for method_name, solver_func in solvers_map.items():
            t0 = time.perf_counter()
            try:
                u_sol, ops, iters = solver_func(K_free.copy(), f_free_b.copy())
            except Exception as ex:
                print(f"Erro em {method_name}, β={beta}: {ex}")
                u_sol, ops, iters = np.zeros(len(f_free_b)), 0, 0
            t1 = time.perf_counter()

            results[method_name]['u_free'].append(u_sol)
            results[method_name]['u_max'].append(np.max(np.abs(u_sol)))
            results[method_name]['ops'].append(ops)
            results[method_name]['iters'].append(iters)
            results[method_name]['time'].append(t1 - t0)

    print("Solução concluída!")

    # 4. Gerar Gráficos e Animação
    print("\n=== GRÁFICOS ===")
    viz = TrussVisualizer(truss, results, betas)
    viz.plot_displacement_vs_force()
    viz.plot_comparisons()
    viz.generate_animation(free_dofs)
    
    # Resumo Final
    print("\n" + "="*60)
    print("RESUMO FINAL (médias sobre β=1..100)")
    for name in results:

        avg_ops   = np.mean(results[name]['ops'])
        avg_iters = np.mean(results[name]['iters'])
        avg_time  = np.mean(results[name]['time']) * 1000
        print(f"{name:<6}: Ops = {avg_ops:>9.1f} | Iters = {avg_iters:>6.1f} | Time = {avg_time:>5.5f}")

if __name__ == "__main__":
    main()