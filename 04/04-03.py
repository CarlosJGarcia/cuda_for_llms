# Backpropagation example

A = 2.0
B = 3.0

C = A * B        # C = 6.0
D = C + 1.0      # D = 7.0
L = D ** 2       # L = 49.0

dL_dL = 1.0                   # Starting gradient. The gradient of L with respect to itself is always 1
dL_dD = dL_dL * (2 * D)       # dL_dD = 1 * 14 = 14.0 Derivative of L = D^2 gives dL/dD = 2D = 14
dL_dC = dL_dD * 1.0           # dL_dC = 14 * 1 = 14.0 Because D = C + 1, the gradient passes through unchanged (dD/dC = 1)
dL_dA = dL_dC * B             # dL_dA = 14 * 3 = 42.0 Because C = A * B, the gradient with respect to A is dL/dC * B = 14 * 3 = 42
dL_dB = dL_dC * A             # dL_dB = 14 * 2 = 28.0 Similarly, the gradient with respect to B is dL/dC * A = 14 * 2 = 28

print(f"\nForward:  A={A}, B={B} -> C={C} -> D={D} -> L={L}")
print(f"Backward: dL/dD={dL_dD}, dL/dC={dL_dC}, dL/dA={dL_dA}, dL/dB={dL_dB}\n")

