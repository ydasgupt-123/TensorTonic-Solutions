def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -> float:
    """
    Returns the final scalar x after the requested iterations.
    """
    # Write code here

    while steps > 0:

        x0 = x0 - lr*(2*a*x0 + b)

        steps = steps -1

    return x0
        