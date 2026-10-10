from xml.etree.ElementTree import tostring

import numpy as np
import scipy as sp

import sympy
from sympy import (init_printing,Matrix,MatMul,integrate,symbols)

init_printing(use_latex='mathjax')
dt, phi= symbols('dt, p')
F_k = Matrix([[1,dt,dt**2/2],
             [0,1,dt],
             [0,0,1]])
Q_c = Matrix([[0,0,0],
             [0,0,0],
             [0,0,1]])*phi

Q = integrate(F_k * Q_c * F_k.T,(dt,0,dt))
print(np.array(Q))
Q = Q/phi
print(MatMul(Q,phi))
print(np.array(Q))
