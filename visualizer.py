import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os

class TrussVisualizer:
    def __init__(self, truss, results, betas, out_dir='./outputs'):
        self.truss = truss
        self.results = results
        self.betas = betas
        self.out_dir = out_dir
        
        self.colors = {'gauss': '#E74C3C', 'lu': '#3498DB', 'jacobi': '#2ECC71', 'gs': '#F39C12'}
        self.labels = {'gauss': 'Eliminação de Gauss', 'lu': 'Fatoração LU', 
                       'jacobi': 'Jacobi', 'gs': 'Gauss-Seidel'}
                       
        if not os.path.exists(self.out_dir):
            os.makedirs(self.out_dir)

    def plot_displacement_vs_force(self):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_facecolor('#0D1117')
        fig.patch.set_facecolor('#0D1117')

        F_values = 1000 * self.betas
        for name in self.results:
            ax.plot(F_values, [v * 1000 for v in self.results[name]['u_max']],
                    label=self.labels[name], color=self.colors[name], linewidth=2.5, alpha=0.9)

        ax.set_xlabel('Força F (N)', color='white', fontsize=13)
        ax.set_ylabel('Deslocamento máximo |u|_max (mm)', color='white', fontsize=13)
        ax.set_title('Deslocamento Máximo vs Força Aplicada', color='white', fontsize=15, fontweight='bold')
        ax.legend(facecolor='#1A1F2E', edgecolor='gray', labelcolor='white', fontsize=11)
        ax.tick_params(colors='white')
        for spine in ax.spines.values(): spine.set_edgecolor('#333')
        ax.grid(True, color='#222', linewidth=0.8)
        
        plt.tight_layout()
        plt.savefig(f'{self.out_dir}/grafico_deslocamento_vs_forca.png', dpi=150, bbox_inches='tight')
        plt.close()

    def plot_comparisons(self):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.patch.set_facecolor('#0D1117')
        for ax in axes: ax.set_facecolor('#0D1117')

        # Operações
        ax = axes[0]
        for name in ['gauss', 'lu']:
            ax.plot(self.betas, self.results[name]['ops'], color=self.colors[name], label=self.labels[name], linewidth=2)
        ax.set_title('Nº de Operações', color='white', fontsize=11)
        
        # Iterações
        ax = axes[1]
        for name in ['jacobi', 'gs']:
            ax.plot(self.betas, self.results[name]['iters'], color=self.colors[name], label=self.labels[name], linewidth=2)
        ax.set_title('Nº de Iterações', color='white', fontsize=11)

        # Tempo
        ax = axes[2]
        for name in self.results:
            ax.plot(self.betas, [t*1000 for t in self.results[name]['time']], color=self.colors[name], label=self.labels[name], linewidth=2)
        ax.set_title('Tempo (ms)', color='white', fontsize=11)

        for ax in axes:
            ax.set_xlabel('β', color='white')
            ax.legend(facecolor='#1A1F2E', edgecolor='gray', labelcolor='white', fontsize=9)
            ax.tick_params(colors='white')
            ax.grid(True, color='#222')
            for spine in ax.spines.values(): spine.set_edgecolor('#333')

        plt.suptitle('Análise Comparativa', color='white', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.out_dir}/grafico_comparativo_metodos.png', dpi=150, bbox_inches='tight')
        plt.close()

    def generate_animation(self, free_dofs):
        fig_anim, ax_anim = plt.subplots(figsize=(8, 6))
        fig_anim.patch.set_facecolor('#0D1117')

        def animate(frame):
            ax_anim.clear()
            ax_anim.set_facecolor('#0D1117')
            beta_f = self.betas[frame]
            u_f = self.results['gauss']['u_free'][frame]
            u_g = self.truss.reconstruct_global_displacement(free_dofs, u_f)
            scale_f = 50

            for n1, n2 in self.truss.connectivity:
                ax_anim.plot([self.truss.node_coords[n1,0], self.truss.node_coords[n2,0]],
                             [self.truss.node_coords[n1,1], self.truss.node_coords[n2,1]],
                             'w-', linewidth=1, alpha=0.2)

            cmap = plt.cm.coolwarm
            for idx, (n1, n2) in enumerate(self.truss.connectivity):
                x = [self.truss.node_coords[n1, 0] + scale_f * u_g[2*n1], self.truss.node_coords[n2, 0] + scale_f * u_g[2*n2]]
                y = [self.truss.node_coords[n1, 1] + scale_f * u_g[2*n1 + 1], self.truss.node_coords[n2, 1] + scale_f * u_g[2*n2 + 1]]
                ax_anim.plot(x, y, color=cmap(idx / len(self.truss.connectivity)), linewidth=2.5)

            for i in range(self.truss.n_nodes):
                xd = self.truss.node_coords[i, 0] + scale_f * u_g[2*i]
                yd = self.truss.node_coords[i, 1] + scale_f * u_g[2*i + 1]
                ax_anim.scatter(xd, yd, c='#E74C3C', s=50, zorder=5)

            for fn in [0, 6]:
                ax_anim.plot(self.truss.node_coords[fn,0], self.truss.node_coords[fn,1], '^', color='#F39C12', markersize=12, zorder=6)

            ax_anim.set_title(f'F = {1000 * beta_f/1000:.0f} kN (β={beta_f})', color='white', fontsize=12)
            ax_anim.set_aspect('equal')
            ax_anim.tick_params(colors='white')
            for spine in ax_anim.spines.values(): spine.set_edgecolor('#333')

        ani = animation.FuncAnimation(fig_anim, animate, frames=len(self.betas), interval=80, blit=False)
        ani.save(f'{self.out_dir}/animacao_trelica.gif', writer='pillow', fps=12, dpi=100)
        plt.close()