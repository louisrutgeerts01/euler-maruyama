import numpy as np

dt = 1
T = 10

# build steps of size dt
times = np.arange(0, T, dt)  # [0, 2, 4, ..., 16]
if times[-1] < T:            # clip: append final endpoint
    times = np.append(times, T)

steps = np.diff(times)       # actual step sizes (last one may be < dt)

print("times:", times)
print("steps:", steps)
print(int(5.9))