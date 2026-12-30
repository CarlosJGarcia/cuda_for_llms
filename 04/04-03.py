# Backpropagation example

A = 2.0
B = 3.0

C = A * B        # C = 6.0
D = C + 1.0      # D = 7.0
L = D ** 2       # L = 49.0

dL_dL = 1.0                   # starting gradient #1
dL_dD = dL_dL * (2 * D)       # dL_dD = 1 * 14 = 14.0 #2
dL_dC = dL_dD * 1.0           # dL_dC = 14 * 1 = 14.0 #3
dL_dA = dL_dC * B             # dL_dA = 14 * 3 = 42.0 #4
dL_dB = dL_dC * A             # dL_dB = 14 * 2 = 28.0 #5

print(f"\nForward:  A={A}, B={B} -> C={C} -> D={D} -> L={L}")
print(f"Backward: dL/dD={dL_dD}, dL/dC={dL_dC}, dL/dA={dL_dA}, dL/dB={dL_dB}\n")