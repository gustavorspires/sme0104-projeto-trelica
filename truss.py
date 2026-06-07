import numpy as np

class Truss:
    def __init__(self, E=200e9, A=1e-4, L1=2.0, alpha_deg=30):
        self.E = E
        self.A = A
        self.EA = E * A
        self.L1 = L1
        self.alpha = np.radians(alpha_deg)
        self.L2 = 2 * L1 * np.sin(self.alpha / 2)
        
        self.n_nodes = 8
        self.node_coords = np.zeros((8, 2))
        self.connectivity = []
        
        self._generate_geometry()

    def _generate_geometry(self):
        center = np.array([0.0, 0.0])
        self.node_coords[7] = center 

        for i in range(7):
            angle = np.pi - i * self.alpha 
            self.node_coords[i] = center + self.L1 * np.array([np.cos(angle), np.sin(angle)])

        for i in range(7):
            self.connectivity.append((7, i))

        for i in range(6):
            self.connectivity.append((i, i+1))
            
        self.connectivity = np.array(self.connectivity)

    def _compute_element_properties(self):
        n_elem = len(self.connectivity)
        lengths = np.zeros(n_elem)
        lx = np.zeros(n_elem)
        ly = np.zeros(n_elem)
        
        for e, (n1, n2) in enumerate(self.connectivity):
            dx = self.node_coords[n2, 0] - self.node_coords[n1, 0]
            dy = self.node_coords[n2, 1] - self.node_coords[n1, 1]
            h = np.sqrt(dx**2 + dy**2)
            lengths[e] = h
            lx[e] = dx / h
            ly[e] = dy / h
            
        return lengths, lx, ly

    def assemble_global_stiffness(self):
        n_dof = 2 * self.n_nodes
        K = np.zeros((n_dof, n_dof))
        lengths, lx_arr, ly_arr = self._compute_element_properties()

        for e, (n1, n2) in enumerate(self.connectivity):
            c = lx_arr[e]
            s = ly_arr[e]
            ke = (self.EA / lengths[e]) * np.array([
                [ c*c,  c*s, -c*c, -c*s],
                [ c*s,  s*s, -c*s, -s*s],
                [-c*c, -c*s,  c*c,  c*s],
                [-c*s, -s*s,  c*s,  s*s]
            ])
            dofs = [2*n1, 2*n1+1, 2*n2, 2*n2+1]
            for i_local, i_global in enumerate(dofs):
                for j_local, j_global in enumerate(dofs):
                    K[i_global, j_global] += ke[i_local, j_local]
        return K

    def apply_boundary_conditions(self, K, f, fixed_dofs):
        n_dof = K.shape[0]
        all_dofs = np.arange(n_dof)
        free_dofs = np.setdiff1d(all_dofs, fixed_dofs)
        K_free = K[np.ix_(free_dofs, free_dofs)]
        f_free = f[free_dofs]
        return K_free, f_free, free_dofs

    def build_force_vector(self, node_index, F_magnitude):
        f = np.zeros(2 * self.n_nodes)
        f[2*node_index + 1] = -F_magnitude 
        return f

    def reconstruct_global_displacement(self, free_dofs, u_free):
        u_global = np.zeros(2 * self.n_nodes)
        u_global[free_dofs] = u_free
        return u_global