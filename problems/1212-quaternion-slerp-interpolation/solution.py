import numpy as np

def slerp(q0, q1, t):
    q0 = np.array(q0, dtype=float)
    q1 = np.array(q1, dtype=float)
    
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    
    dot = np.dot(q0, q1)
    
    if dot < 0.0:
        q1 = -q1
        dot = -dot
        
    dot = np.clip(dot, -1.0, 1.0)
    
    if dot > 0.9995:
        result = q0 + t * (q1 - q0)
        result = result / np.linalg.norm(result)
        return result.tolist()
        
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    
    theta = theta_0 * t
    sin_theta = np.sin(theta)
    
    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = sin_theta / sin_theta_0
    
    result = s0 * q0 + s1 * q1
    return result.tolist()
    