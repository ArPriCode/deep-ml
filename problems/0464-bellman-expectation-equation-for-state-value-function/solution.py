import numpy as np

def bellman_expectation_value(P, R, policy, gamma):
    P = np.asarray(P, dtype=float)
    R = np.asarray(R, dtype=float)
    policy = np.asarray(policy, dtype=float)
    
    P_pi = np.einsum('sa,sat->st', policy, P)
    R_pi = np.einsum('sa,sat,sat->s', policy, P, R)
    
    num_states = P.shape[0]
    A = np.eye(num_states) - gamma * P_pi
    
    return np.linalg.solve(A, R_pi)