#include <iostream>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <omp.h>
#include <limits>
#include <string>
#include <fstream>
#include <filesystem>

using namespace std;
namespace fs = std::filesystem;

struct ModelParameters {
    double S0;
    double K;
    double r;
    double delta;
    double sigma;
    double T;
};


struct PrecomputedConstants {
    double sqrtT;
    double drift;
    double vol;
    double disc;
    double scaledS0;
};


PrecomputedConstants precompute(const ModelParameters& p) {
    PrecomputedConstants c{};
    c.sqrtT = std::sqrt(p.T);
    c.drift = (p.r - p.delta - 0.5 * p.sigma * p.sigma) * p.T;
    c.vol = p.sigma * c.sqrtT;
    c.disc = std::exp(-p.r * p.T);
    c.scaledS0 = p.S0 * std::exp(c.drift);
    return c;
}


double normalCDF(double x) {
    return 0.5 * std::erfc(-x / std::sqrt(2.0));
}


double inverseNormalCDF(double p) {
    p = std::clamp(p, 1e-15, 1.0 - 1e-15);
    const double a[] = { -3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,  1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00 };
    const double b[] = { -5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,  6.680131188771972e+01, -1.328068155288572e+01 };
    const double c[] = { -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464837e+00,  2.938163982698783e+00 };
    const double d[] = { 7.784695709041462e-03,  3.224671290700398e-01, 2.445134137142996e+00,  3.754408661907416e+00 };
    const double low = 0.02425;
    const double high = 1.0 - low;

    if (p < low) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    else if (p <= high) {
        double q = p - 0.5;
        double t = q * q;
        return (((((a[0] * t + a[1]) * t + a[2]) * t + a[3]) * t + a[4]) * t + a[5]) * q / (((((b[0] * t + b[1]) * t + b[2]) * t + b[3]) * t + b[4]) * t + 1.0);
    }
    else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
}


double blackScholes(const ModelParameters& p) {
    double sqrtT = std::sqrt(p.T);
    double d1 = (std::log(p.S0 / p.K) + (p.r - p.delta + 0.5 * p.sigma * p.sigma) * p.T) / (p.sigma * sqrtT);
    double d2 = d1 - p.sigma * sqrtT;
    return p.S0 * std::exp(-p.delta * p.T) * normalCDF(d1) - p.K * std::exp(-p.r * p.T) * normalCDF(d2);
}


double benchmarkBlackScholes(const ModelParameters& p, double& exactPrice, int runs = 100000) {
    volatile double sink = 0.0;
    double start = omp_get_wtime();
    for (int i = 0; i < runs; ++i) {
        ModelParameters tmp = p;
        tmp.S0 += (i & 1) * 1e-12;
        sink = blackScholes(tmp);
    }
    double elapsed = omp_get_wtime() - start;
    exactPrice = blackScholes(p);
    return elapsed / static_cast<double>(runs);
}


inline double fastPayoff(double Z, double K, const PrecomputedConstants& c) {
    double ST = c.scaledS0 * std::exp(c.vol * Z);
    return (ST > K) ? (ST - K) : 0.0;
}


class MCG59 {
private:
    static constexpr uint64_t mod = (1ULL << 59);
    static constexpr uint64_t mask = mod - 1;
    static constexpr uint64_t a = 302875106592253ULL;
    uint64_t state;

public:
    explicit MCG59(uint64_t seed) {
        state = normalizeSeed(seed);
    }

    static uint64_t normalizeSeed(uint64_t seed) {
        uint64_t s = seed & mask;
        if (s == 0) {
            s = 1;
        }
        if ((s & 1ULL) == 0) {
            s++;
        }
        return s;
    }

    static uint64_t multiplyMod(uint64_t x, uint64_t y) {
        __uint128_t prod = static_cast<__uint128_t>(x) * static_cast<__uint128_t>(y);
        return static_cast<uint64_t>(prod) & mask;
    }

    static uint64_t powerMod(uint64_t base, uint64_t exponent) {
        uint64_t result = 1;
        base &= mask;
        while (exponent > 0) {
            if (exponent & 1ULL) {
                result = multiplyMod(result, base);
            }
            base = multiplyMod(base, base);
            exponent >>= 1;
        }
        return result;
    }

    static double toUniform(uint64_t s) {
        return static_cast<double>(s) / static_cast<double>(mod);
    }

    double next() {
        state = multiplyMod(state, a);
        return toUniform(state);
    }

    static uint64_t getMultiplier() {
        return a;
    }
};


class Sobol1DGenerator {
private:
    static constexpr int bits = 32;
    static constexpr double scale = 1.0 / 4294967296.0;
    uint32_t direction[bits];

public:
    Sobol1DGenerator() {
        for (int j = 0; j < bits; ++j) {
            direction[j] = (1u << (bits - 1 - j));
        }
    }

    double get(uint64_t index) const {
        uint64_t g = index ^ (index >> 1);
        uint32_t x = 0;
        for (int bit = 0; bit < bits; ++bit) {
            if ((g >> bit) & 1ULL) {
                x ^= direction[bit];
            }
        }
        double u = static_cast<double>(x) * scale;
        return std::clamp(u, 1e-15, 1.0 - 1e-15);
    }
};


double monteCarloMCG59(long long N, const ModelParameters& p, uint64_t seed, int& actualThreads) {
    double totalSum = 0.0;
    const PrecomputedConstants c = precompute(p);
    const uint64_t initState = MCG59::normalizeSeed(seed);
    const uint64_t multiplier = MCG59::getMultiplier();

#pragma omp parallel reduction(+:totalSum)
    {
#pragma omp single
        {
            actualThreads = omp_get_num_threads();
        }

        const int threadId = omp_get_thread_num();
        const int threadCount = omp_get_num_threads();

        const uint64_t stride = MCG59::powerMod(multiplier, static_cast<uint64_t>(threadCount));
        uint64_t state = MCG59::multiplyMod(initState, MCG59::powerMod(multiplier, static_cast<uint64_t>(threadId + 1)));

        double localSum = 0.0;
        for (long long i = threadId; i < N; i += threadCount) {
            double u = MCG59::toUniform(state);
            double Z = inverseNormalCDF(u);
            localSum += fastPayoff(Z, p.K, c);
            state = MCG59::multiplyMod(state, stride);
        }
        totalSum += localSum;
    }

    return c.disc * (totalSum / static_cast<double>(N));
}


double monteCarloSobol(long long N, const ModelParameters& p, int& actualThreads) {
    double totalSum = 0.0;
    const PrecomputedConstants c = precompute(p);
    const Sobol1DGenerator sobol;

#pragma omp parallel reduction(+:totalSum)
    {
#pragma omp single
        {
            actualThreads = omp_get_num_threads();
        }

        double localSum = 0.0;
#pragma omp for schedule(static)
        for (long long i = 0; i < N; ++i) {
            double u = sobol.get(static_cast<uint64_t>(i + 1));
            double Z = inverseNormalCDF(u);
            localSum += fastPayoff(Z, p.K, c);
        }
        totalSum += localSum;
    }

    return c.disc * (totalSum / static_cast<double>(N));
}

double absoluteError(double calculated, double exact) {
    return std::abs(calculated - exact);
}

double relativeError(double calculated, double exact) {
    if (std::abs(exact) < std::numeric_limits<double>::epsilon()) {
        return 0.0;
    }
    return absoluteError(calculated, exact) / std::abs(exact) * 100.0;
}


int main(int argc, char* argv[]) {
    ModelParameters p{};
    long long N = 0;
    int num_threads = 0;
    int repetition = 0;

    if (argc == 10) {
        try {
            p.S0 = std::stod(argv[1]);
            p.K = std::stod(argv[2]);
            p.r = std::stod(argv[3]);
            p.delta = std::stod(argv[4]);
            p.sigma = std::stod(argv[5]);
            p.T = std::stod(argv[6]);
            N = std::stoll(argv[7]);
            num_threads = std::stoi(argv[8]);
            repetition = std::stoi(argv[9]);
        }
        catch (...) {
            cerr << "Неверный ввод\n";
            return 1;
        }
    }
    else if (argc == 1) {
        p = { 100.0, 100.0, 0.05, 0.0, 0.2, 1.0 };
        N = 1000000;
        num_threads = 4;
        repetition = 1;
        cout << "Запуск кода с дефолтными параметрами...\n";
    }
    else {
        cerr << "Usage: task <S0> <K> <r> <delta> <sigma> <T> <N> <threads> <repetition>\n";
        return 1;
    }

    if (!std::isfinite(p.S0) || !std::isfinite(p.K) || !std::isfinite(p.r) || !std::isfinite(p.delta) || !std::isfinite(p.sigma) || !std::isfinite(p.T) || p.S0 <= 0.0 || p.K <= 0.0 || p.sigma <= 0.0 || p.T <= 0.0 || p.r < 0.0 || p.delta < 0.0 || N <= 0 || num_threads <= 0 || repetition <= 0) {
        cerr << "Некорректные вводные данные\n";
        return 1;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(num_threads);

    const uint64_t seed = 123456789ULL;

    double exactPrice = 0.0;
    double timeAnalytical = benchmarkBlackScholes(p, exactPrice, 100000);

    int actualThreadsMCG59 = 0;
    int actualThreadsSobol = 0;

    double start = omp_get_wtime();
    double priceMCG59 = monteCarloMCG59(N, p, seed, actualThreadsMCG59);
    double timeMCG59 = omp_get_wtime() - start;

    start = omp_get_wtime();
    double priceSobol = monteCarloSobol(N, p, actualThreadsSobol);
    double timeSobol = omp_get_wtime() - start;

    double errorMCG59 = relativeError(priceMCG59, exactPrice);
    double errorSobol = relativeError(priceSobol, exactPrice);

    std::error_code ec;
    fs::create_directories("results", ec);

    const string csvPath = "results/results.csv";
    bool writeHeader = !fs::exists(csvPath) || fs::file_size(csvPath) == 0;

    ofstream csv(csvPath, ios::app);
    if (!csv.is_open()) {
        cerr << "Невозможно открыть файл" << csvPath << "\n";
        return 1;
    }

    if (writeHeader) {
        csv << "S0,K,r,delta,sigma,T,N,requested_threads,actual_threads_mcg59,actual_threads_sobol,Analytical_Time,MCG59_Time,Sobol_Time,Analytical_Price,MCG59_Price,Sobol_Price,MCG59_Error,Sobol_Error,Repetition\n";
    }

    csv << fixed << setprecision(12) << p.S0 << "," << p.K << "," << p.r << "," << p.delta << "," << p.sigma << "," << p.T << "," << N << "," << num_threads << "," << actualThreadsMCG59 << "," << actualThreadsSobol << "," << timeAnalytical << "," << timeMCG59 << "," << timeSobol << "," << exactPrice << "," << priceMCG59 << "," << priceSobol << "," << errorMCG59 << "," << errorSobol << "," << repetition << "\n";
    csv.close();

    cout << fixed << setprecision(8) << "Analytical: " << exactPrice << " (time: " << timeAnalytical * 1e6 << " us)\n" << "MCG59:      " << priceMCG59 << " (err: " << errorMCG59 << "%, time: " << timeMCG59 << "s, threads: " << actualThreadsMCG59 << ")\n" << "Sobol:      " << priceSobol << " (err: " << errorSobol << "%, time: " << timeSobol << "s, threads: " << actualThreadsSobol << ")\n";

    return 0;
}
