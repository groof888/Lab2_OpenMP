#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <string>
#include <tuple>
#include <filesystem>
#include <omp.h>

using namespace std;


const double C = 20.0;
const double EPSILON = 1e-6;
const int MAX_ITERATIONS = 100000;

const double SOURCE_RADIUS = 0.1;
const double SOURCE_POWER = -100.0;


const vector<int> GRID_SIZES = {50, 100, 150, 200};
const vector<int> THREAD_COUNTS = {1, 2, 4, 8};
const vector<int> BLOCK_SIZES = {4, 8, 16};
const int REPEATS = 3;


double source(double x, double y) {
    double dx = x - 0.5;
    double dy = y - 0.5;

    if (dx * dx + dy * dy <= SOURCE_RADIUS * SOURCE_RADIUS) {
        return SOURCE_POWER;
    }

    return 0.0;
}

vector<vector<double>> createGrid(int N) {
    vector<vector<double>> u(N, vector<double>(N, 0.0));

    for (int i = 0; i < N; i++) {
        u[i][0] = C;
        u[i][N - 1] = C;
        u[0][i] = C;
        u[N - 1][i] = C;
    }

    return u;
}

int solveSequential(vector<vector<double>>& u, int N) {
    const double h = 1.0 / (N - 1);
    const double h2 = h * h;

    int iterations = 0;
    double maxDiff;

    do {
        maxDiff = 0.0;

        for (int i = 1; i < N - 1; i++) {
            for (int j = 1; j < N - 1; j++) {
                double oldValue = u[i][j];

                double x = i * h;
                double y = j * h;
                double f = source(x, y);

                u[i][j] = 0.25 * (
                    u[i - 1][j] +
                    u[i + 1][j] +
                    u[i][j - 1] +
                    u[i][j + 1] -
                    h2 * f
                );

                maxDiff = max(maxDiff, abs(u[i][j] - oldValue));
            }
        }

        iterations++;

    } while (maxDiff >= EPSILON && iterations < MAX_ITERATIONS);

    return iterations;
}


int solveWavefront(vector<vector<double>>& u, int N, int numThreads) {
    const double h = 1.0 / (N - 1);
    const double h2 = h * h;

    int iterations = 0;
    double maxDiff = 0.0;
    bool finished = false;

    const int maxThreads = omp_get_max_threads();
    vector<double> threadMaxDiff(maxThreads, 0.0);

    #pragma omp parallel shared(u, threadMaxDiff, maxDiff, iterations, finished)
    {
        const int tid = omp_get_thread_num();
        double localMaxDiff = 0.0;

        while (!finished) {
            localMaxDiff = 0.0;

            // Узлы одной побочной диагонали независимы.
            for (int wave = 2; wave <= 2 * (N - 2); wave++) {
                int firstI = max(1, wave - (N - 2));
                int lastI = min(N - 2, wave - 1);

                #pragma omp for schedule(static)
                for (int i = firstI; i <= lastI; i++) {
                    int j = wave - i;

                    double oldValue = u[i][j];
                    double x = i * h;
                    double y = j * h;
                    double f = source(x, y);

                    u[i][j] = 0.25 * (
                        u[i - 1][j] +
                        u[i + 1][j] +
                        u[i][j - 1] +
                        u[i][j + 1] -
                        h2 * f
                    );

                    localMaxDiff = max(localMaxDiff, abs(u[i][j] - oldValue));
                }
            }

            threadMaxDiff[tid] = localMaxDiff;

            #pragma omp barrier

            #pragma omp single
            {
                maxDiff = *max_element(
                    threadMaxDiff.begin(),
                    threadMaxDiff.end()
                );

                iterations++;
                finished = (maxDiff < EPSILON ||
                            iterations >= MAX_ITERATIONS);
            }
        }
    }

    return iterations;
}


int solveBlockedWavefront(
    vector<vector<double>>& u,
    int N,
    int numThreads,
    int blockSize
) {
    const double h = 1.0 / (N - 1);
    const double h2 = h * h;

    int iterations = 0;

    const int innerSize = N - 2;
    const int numBlocks = (innerSize + blockSize - 1) / blockSize;

    double iterationMaxDiff = 0.0;
    double waveMaxDiff = 0.0;
    bool finished = false;

    #pragma omp parallel shared(u, iterationMaxDiff, waveMaxDiff, iterations, finished)
    {
        while (!finished) {
            #pragma omp single
            {
                iterationMaxDiff = 0.0;
            }

            for (int wave = 0; wave <= 2 * (numBlocks - 1); wave++) {
                int firstBlockI = max(0, wave - (numBlocks - 1));
                int lastBlockI = min(numBlocks - 1, wave);

                #pragma omp single
                {
                    waveMaxDiff = 0.0;
                }

                #pragma omp for schedule(static) reduction(max: waveMaxDiff)
                for (int bi = firstBlockI; bi <= lastBlockI; bi++) {
                    int bj = wave - bi;

                    int startI = 1 + bi * blockSize;
                    int endI = min(N - 1, startI + blockSize);

                    int startJ = 1 + bj * blockSize;
                    int endJ = min(N - 1, startJ + blockSize);

                    // Внутри блока узлы обновляются последовательно.
                    for (int i = startI; i < endI; i++) {
                        for (int j = startJ; j < endJ; j++) {
                            double oldValue = u[i][j];

                            double x = i * h;
                            double y = j * h;
                            double f = source(x, y);

                            u[i][j] = 0.25 * (
                                u[i - 1][j] +
                                u[i + 1][j] +
                                u[i][j - 1] +
                                u[i][j + 1] -
                                h2 * f
                            );

                            waveMaxDiff = max(
                                waveMaxDiff,
                                abs(u[i][j] - oldValue)
                            );
                        }
                    }
                }

                #pragma omp single
                {
                    iterationMaxDiff = max(iterationMaxDiff, waveMaxDiff);
                }
            }

            #pragma omp single
            {
                iterations++;
                finished = (iterationMaxDiff < EPSILON ||
                            iterations >= MAX_ITERATIONS);
            }
        }
    }

    return iterations;
}


double getMaxTemperature(const vector<vector<double>>& u) {
    double result = C;

    for (const auto& row : u) {
        for (double value : row) {
            result = max(result, value);
        }
    }

    return result;
}

double getMaxAbsDifference(
    const vector<vector<double>>& a,
    const vector<vector<double>>& b
) {
    double result = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        for (size_t j = 0; j < a[i].size(); j++) {
            result = max(result, abs(a[i][j] - b[i][j]));
        }
    }

    return result;
}

void saveResults(const vector<vector<double>>& u, int N, const string& filename) {
    ofstream file(filename);
    if (!file.is_open()) {
        cerr << "Cannot open file: " << filename << '\n';
        return;
    }
    file << setprecision(17);
    for (const auto& row : u) {
        for (size_t j = 0; j < row.size(); ++j) {
            if (j) file << ',';
            file << row[j];
        }
        file << '\n';
    }
}

vector<vector<double>> loadResults(int N, const string& filename) {
    ifstream file(filename);
    if (!file.is_open()) return {};
    vector<vector<double>> u(N, vector<double>(N));
    string line;
    for (int i = 0; i < N; ++i) {
        if (!getline(file, line)) return {};
        istringstream row(line);
        string value;
        for (int j = 0; j < N; ++j) {
            if (!getline(row, value, ',')) return {};
            try { u[i][j] = stod(value); }
            catch (...) { return {}; }
        }
    }
    return u;
}

int main(int argc, char* argv[]) {
    if (argc < 4 || argc > 5) {
        cerr << "Usage: ./task3 <sequential|wavefront|blocked> <grid_size> <threads> [block_size]\n";
        return 1;
    }

    const string method = argv[1];
    const int N = stoi(argv[2]);
    const int threads = stoi(argv[3]);
    const int blockSize = (argc == 5) ? stoi(argv[4]) : 0;

    if (N < 3 || threads < 1 ||
        (method != "sequential" && method != "wavefront" && method != "blocked") ||
        (method == "blocked" && blockSize < 1)) {
        cerr << "Invalid arguments.\n";
        return 1;
    }

    filesystem::create_directories("results");
    vector<vector<double>> u = createGrid(N);
    int iterations = 0;

    if (method != "sequential") {
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
    }

    const double start = omp_get_wtime();
    if (method == "sequential") {
        iterations = solveSequential(u, N);
    } else if (method == "wavefront") {
        iterations = solveWavefront(u, N, threads);
    } else {
        iterations = solveBlockedWavefront(u, N, threads, blockSize);
    }
    const double elapsed = omp_get_wtime() - start;

    const double maxTemperature = getMaxTemperature(u);
    double maxDifference = 0.0;

    const string referenceFile = "results/temperature_reference_N" + to_string(N) + ".csv";
    if (method == "sequential") {
        saveResults(u, N, referenceFile);
    } else {
        vector<vector<double>> reference = loadResults(N, referenceFile);
        if (reference.empty()) {
            cerr << "Reference field not found. Run the sequential method first for N=" << N << ".\n";
            return 2;
        }
        maxDifference = getMaxAbsDifference(reference, u);
    }

    cout << setprecision(12)
         << "RESULT," << method << ',' << N << ',' << threads << ','
         << blockSize << ',' << iterations << ',' << elapsed << ','
         << maxTemperature << ',' << maxDifference << '\n';
    return 0;
}
