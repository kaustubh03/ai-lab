# Minimize f(x) = (x − 3)² + 2 with pure Python — no libraries. The derivative is f'(x) = 2(x − 3).

# Start at x = -5, learning rate 0.1.
# Loop 50 times: x = x - 0.1 * 2*(x-3); print x and f(x).
# Watch it converge to x ≈ 3. Now set the learning rate to 1.1 and watch it explode — you just discovered why learning rate matters.
# Commit ch2_gradient_descent.py to ai-lab.

x= -5
learning_rate = 0.1

def f(x):
    return (x-3)**2 + 2

def f_prime(x):
    return 2 * (x - 3)

print("learning rate = 0.1")

for i in range(50):
    x = x-learning_rate * f_prime(x)
    print(f"step {i+1}: x = {x:.5f}, f(x) = {f(x):.5f}")

print("\nlearning rate = 1.1")

for i in range(50):
    x = x-1.1 * f_prime(x)
    print(f"step {i+1}: x = {x:.5f}, f(x) = {f(x):.5f}")