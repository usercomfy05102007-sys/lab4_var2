#define NOMINMAX
#include <windows.h>
#include <mpi.h>
#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <cmath>
#include <cstdlib>

using namespace std;

inline double calcFormula(double a, double b) {
    return 0.28 * a * a - 1.0 * a + 3.4 + (2.6 * b * b - 0.8) * a + 0.15;
}

int main(int argc, char** argv) {
    SetConsoleOutputCP(1251);
    SetConsoleCP(1251);

    MPI_Init(&argc, &argv);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = 1000000;
    if (argc >= 2) {
        int parsed = atoi(argv[1]);
        if (parsed >= 10000 && parsed <= 1000000) {
            N = parsed;
        }
    }

    const int repeats = 100;

    vector<double> A, B, C_seq, C_mpi;
    double tSeqMs = 0.0;
    double sumSeq = 0.0;

    vector<int> counts(size), displs(size);
    int base = N / size;
    int rem = N % size;
    int offset = 0;
    for (int i = 0; i < size; i++) {
        counts[i] = base + (i < rem ? 1 : 0);
        displs[i] = offset;
        offset += counts[i];
    }

    int localN = counts[rank];
    vector<double> localA(localN), localB(localN), localC(localN);

    if (rank == 0) {
        A.resize(N);
        B.resize(N);
        C_seq.resize(N);
        C_mpi.resize(N);

        mt19937 gen(42);
        uniform_real_distribution<double> dist(-1.0, 1.0);
        for (int i = 0; i < N; i++) {
            A[i] = dist(gen);
            B[i] = dist(gen);
        }

        double t0 = MPI_Wtime();
        for (int r = 0; r < repeats; r++) {
            for (int i = 0; i < N; i++) {
                C_seq[i] = calcFormula(A[i], B[i]);
            }
        }
        tSeqMs = (MPI_Wtime() - t0) * 1000.0 / repeats;

        for (int i = 0; i < N; i++) sumSeq += C_seq[i];
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double tStart = MPI_Wtime();

    MPI_Scatterv(rank == 0 ? A.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
        localA.data(), localN, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(rank == 0 ? B.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
        localB.data(), localN, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int r = 0; r < repeats; r++) {
        for (int i = 0; i < localN; i++) {
            localC[i] = calcFormula(localA[i], localB[i]);
        }
    }

    MPI_Gatherv(localC.data(), localN, MPI_DOUBLE,
        rank == 0 ? C_mpi.data() : nullptr, counts.data(), displs.data(), MPI_DOUBLE,
        0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double tMpiMs = (MPI_Wtime() - tStart) * 1000.0 / repeats;

    if (rank == 0) {
        double sumMpi = 0.0;
        for (int i = 0; i < N; i++) sumMpi += C_mpi[i];
        bool ok = fabs(sumSeq - sumMpi) < 1e-6;

        cout << "Розмірність масиву N: " << N << "\n";
        cout << "Кількість MPI-процесів: " << size << "\n\n";

        cout << fixed << setprecision(6);
        cout << "Перші елементи (i, A[i], B[i], C[i]):\n";
        for (int i = 0; i < 5; i++) {
            cout << i << ": " << A[i] << "  " << B[i] << "  " << C_mpi[i] << "\n";
        }
        cout << "Контрольна сума (послідовно): " << sumSeq << "\n";
        cout << "Контрольна сума (MPI):        " << sumMpi
            << (ok ? " (збігається)\n\n" : " (НЕ збігається!)\n\n");

        cout << fixed << setprecision(4);
        cout << "Послідовно: " << tSeqMs << " мс\n";
        cout << "Паралельно (MPI, " << size << " проц.): " << tMpiMs << " мс\n";
        cout << "Прискорення: x" << (tSeqMs / tMpiMs) << "\n";
    }

    MPI_Finalize();
    return 0;
}