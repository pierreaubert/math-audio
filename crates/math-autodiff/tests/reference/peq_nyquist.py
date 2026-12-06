"""Generate 70-digit RBJ peak-filter response and raw-parameter derivatives."""
from decimal import Decimal as D, getcontext

getcontext().prec = 70
PI = D("3.141592653589793238462643383279502884197169399375105820974944592307816")


def sincos(x):
    sin, cos, sin_term, cos_term = x, D(1), x, D(1)
    for n in range(1, 120):
        sin_term *= -x * x / D((2 * n) * (2 * n + 1))
        cos_term *= -x * x / D((2 * n - 1) * (2 * n))
        sin += sin_term
        cos += cos_term
    return sin, cos


def response(params, fft_size, bin_index):
    frequency = D(24000) / (1 + (-params[0]).exp())
    q = params[1].exp()
    amplitude = (D(10).ln() * params[2] / D(40)).exp()
    sine, cosine = sincos(2 * PI * frequency / D(48000))
    alpha = sine / (2 * q)
    numerator = [1 + alpha * amplitude, -2 * cosine, 1 - alpha * amplitude]
    denominator = [1 + alpha / amplitude, -2 * cosine, 1 - alpha / amplitude]
    sine, cosine = sincos(2 * PI * D(bin_index) / D(fft_size))
    sine2, cosine2 = sincos(4 * PI * D(bin_index) / D(fft_size))
    nr = numerator[0] + numerator[1] * cosine + numerator[2] * cosine2
    ni = -numerator[1] * sine - numerator[2] * sine2
    dr = denominator[0] + denominator[1] * cosine + denominator[2] * cosine2
    di = -denominator[1] * sine - denominator[2] * sine2
    norm = dr * dr + di * di
    return (nr * dr + ni * di) / norm, (ni * dr - nr * di) / norm, denominator[2] / denominator[0]


def generate(odds, fft_size, bin_index):
    params = [D(odds).ln(), D("19.5").ln(), D(12)]
    real, imaginary, a2 = response(params, fft_size, bin_index)
    print(f"odds={odds}: response={real}, {imaginary}; pole magnitude={a2.sqrt()}")
    step = D("1e-20")
    for i in range(3):
        plus, minus = params.copy(), params.copy()
        plus[i] += step
        minus[i] -= step
        high = response(plus, fft_size, bin_index)
        low = response(minus, fft_size, bin_index)
        gradient = ((high[0] + D("0.7") * high[1]) - (low[0] + D("0.7") * low[1])) / (2 * step)
        print(f"  gradient[{i}]={gradient}")


if __name__ == "__main__":
    generate(255, 512, 255)
    generate(2399, 8192, 4095)
