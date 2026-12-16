
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <array>
#include <iomanip>
#include <omp.h>

using namespace std;

struct Record {
    string id;
    string sequence;
};

vector<Record> read_fasta(const string& path) {
    ifstream file(path);

    if (!file)
        throw runtime_error("Cannot open FASTA file");

    vector<Record> records;
    string line;

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        if (line.empty())
            continue;

        if (line[0] == '>') {
            records.push_back({line.substr(1), ""});
        }
        else {
            if (records.empty())
                throw runtime_error("Invalid FASTA file");

            records.back().sequence += line;
        }
    }

    return records;
}

struct Matrix {
    array<int, 256> index;
    vector<vector<int>> scores;

    Matrix(const string& path) {
        index.fill(-1);

        if (path == "DNA") {
            string alphabet = "ACGT";
            scores.assign(4, vector<int>(4, -1));

            for (int i = 0; i < 4; i++) {
                index[(unsigned char)alphabet[i]] = i;
                scores[i][i] = 2;
            }

            return;
        }

        ifstream file(path);

        int n;
        string alphabet;

        if (!(file >> n >> alphabet) ||
            n <= 0 || n > 256 ||
            alphabet.size() != (size_t)n)
            throw runtime_error("Invalid matrix");

        scores.assign(n, vector<int>(n));

        for (int i = 0; i < n; i++) {
            index[(unsigned char)alphabet[i]] = i;

            for (int j = 0; j < n; j++) {
                if (!(file >> scores[i][j]))
                    throw runtime_error("Incomplete matrix");
            }
        }
    }

    vector<int> encode(const string& s) const {
        vector<int> result;
        result.reserve(s.size());

        for (unsigned char c : s) {
            if (index[c] < 0)
                throw runtime_error("Invalid residue");

            result.push_back(index[c]);
        }

        return result;
    }
};

int align_score(
    const vector<int>& q,
    const vector<int>& t,
    const Matrix& matrix,
    int go,
    int ge
) {
    const int NEG_INF =
        numeric_limits<int>::min() / 4;

    size_t n = t.size();

    vector<int> prev(n + 1, 0);
    vector<int> curr(n + 1, 0);
    vector<int> F(n + 1, NEG_INF);

    int best = 0;

    for (size_t i = 1; i <= q.size(); i++) {
        int E = NEG_INF;
        curr[0] = 0;

        for (size_t j = 1; j <= n; j++) {

            E = max(
                curr[j-1] - go,
                E - ge
            );

            F[j] = max(
                prev[j] - go,
                F[j] - ge
            );

            curr[j] = max({
                0,
                prev[j-1] +
                    matrix.scores[q[i-1]][t[j-1]],
                E,
                F[j]
            });

            best = max(best, curr[j]);
        }

        swap(prev, curr);
    }

    return best;
}

int main(int argc, char* argv[]) {
    if (argc != 8) {
        cerr << "Usage: QUERY_FASTA DATABASE_FASTA "
             << "MATRIX OPEN EXTEND THREADS SCHEDULE\n";
        return 1;
    }

    try {
        auto query_records = read_fasta(argv[1]);
        auto database = read_fasta(argv[2]);

        if (query_records.size() != 1 || database.empty())
            throw runtime_error("Invalid input records");

        Matrix matrix(argv[3]);

        int go = stoi(argv[4]);
        int ge = stoi(argv[5]);
        int threads = stoi(argv[6]);

        string schedule = argv[7];

        if (go < ge || ge <= 0 || threads <= 0)
            throw runtime_error("Invalid parameters");

        omp_set_dynamic(0);
        omp_set_num_threads(threads);

        if (schedule == "static")
            omp_set_schedule(omp_sched_static, 0);
        else if (schedule == "dynamic")
            omp_set_schedule(omp_sched_dynamic, 1);
        else if (schedule == "guided")
            omp_set_schedule(omp_sched_guided, 1);
        else
            throw runtime_error("Invalid schedule");

        auto query = matrix.encode(
            query_records[0].sequence
        );

        vector<vector<int>> targets;
        long long total_cells = 0;

        for (const auto& record : database) {
            targets.push_back(
                matrix.encode(record.sequence)
            );

            total_cells +=
                (long long)query.size() *
                record.sequence.size();
        }

        vector<int> scores(database.size(), 0);

        int actual_threads = 0;

        double start = omp_get_wtime();

        #pragma omp parallel
        {
            #pragma omp single
            actual_threads = omp_get_num_threads();

            #pragma omp for schedule(runtime)
            for (long long i = 0;
                 i < (long long)database.size(); i++) {

                scores[i] = align_score(
                    query,
                    targets[i],
                    matrix,
                    go,
                    ge
                );
            }
        }

        double elapsed = omp_get_wtime() - start;

        double gcups = elapsed > 0
            ? total_cells / (elapsed * 1e9)
            : 0;

        cout << fixed << setprecision(9);

        cout << "TIME," << elapsed << "\n";
        cout << "GCUPS," << gcups << "\n";
        cout << "CELLS," << total_cells << "\n";
        cout << "THREADS," << actual_threads << "\n";

        for (size_t i = 0; i < database.size(); i++) {
            cout << "SCORE," << i << ","
                 << scores[i] << "\n";
        }

    } catch (const exception& e) {
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
