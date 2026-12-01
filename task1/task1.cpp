
#include <iostream>
#include <random>
#include <iomanip>
#include <omp.h>
#include <cstdlib>
#include <cerrno>
#include <climits>

bool parse_positive_long_long(const char* text, long long& value) {
    errno = 0;
    char* end = nullptr;

    long long result = std::strtoll(text, &end, 10);

    if (errno != 0 || end == text || *end != '\0' || result <= 0) {
        return false;
    }

    value = result;
    return true;
}

bool parse_positive_int(const char* text, int& value) {
    long long result;

    if (!parse_positive_long_long(text, result) || result > INT_MAX) {
        return false;
    }

    value = static_cast<int>(result);
    return true;
}


int main(int argc, char* argv[]) {

    if (argc != 4) {
        std::cerr << "Usage: ./task1 <N> <threads> <repetition>\n";
        return 1;
    }

    long long N;
    int num_threads;
    int repetition;

    if (!parse_positive_long_long(argv[1], N) ||
        !parse_positive_int(argv[2], num_threads) ||
        !parse_positive_int(argv[3], repetition)) {

        std::cerr << "Error: N, threads and repetition must be positive integers.\n";
        return 1;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(num_threads);


    std::uint64_t base_seed =
        12345ULL + static_cast<std::uint64_t>(repetition) * 1000003ULL;


    long long inside_serial = 0;

    double start_serial = omp_get_wtime();

    std::seed_seq serial_seed{
        static_cast<std::uint32_t>(base_seed & 0xFFFFFFFFULL),
        static_cast<std::uint32_t>(base_seed >> 32)
    };

    std::mt19937_64 gen_serial(serial_seed);

    std::uniform_real_distribution<double> dist_serial(-1.0, 1.0);

    for (long long i = 0; i < N; i++) {

        double x = dist_serial(gen_serial);
        double y = dist_serial(gen_serial);

        if (x * x + y * y <= 1.0) {
            inside_serial++;
        }
    }

    double end_serial = omp_get_wtime();

    double time_serial = end_serial - start_serial;

    double pi_serial = 4.0 * static_cast<double>(inside_serial) / N;



    long long inside_parallel = 0;

    int actual_threads = 0;

    double start_parallel = omp_get_wtime();

    #pragma omp parallel reduction(+:inside_parallel)
    {
        int thread_id = omp_get_thread_num();

        std::seed_seq thread_seed{
            static_cast<std::uint32_t>(base_seed & 0xFFFFFFFFULL),
            static_cast<std::uint32_t>(base_seed >> 32),
            static_cast<std::uint32_t>(thread_id)
        };

        std::mt19937_64 gen_parallel(thread_seed);

        std::uniform_real_distribution<double> dist_parallel(-1.0, 1.0);

        #pragma omp single
        {
            actual_threads = omp_get_num_threads();
        }
        #pragma omp for schedule(static)
        for (long long i = 0; i < N; i++) {

            double x = dist_parallel(gen_parallel);
            double y = dist_parallel(gen_parallel);

            if (x * x + y * y <= 1.0) {
                inside_parallel++;
            }
        }
    }

    double end_parallel = omp_get_wtime();

    double time_parallel = end_parallel - start_parallel;

    double pi_parallel =
        4.0 * static_cast<double>(inside_parallel) / N;


    std::cout << std::fixed << std::setprecision(12);

    std::cout << N << ","
              << num_threads << ","
              << actual_threads << ","
              << time_serial << ","
              << time_parallel << ","
              << pi_serial << ","
              << pi_parallel << "\n";

    return 0;
}
