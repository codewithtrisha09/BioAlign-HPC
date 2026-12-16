
#include <immintrin.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <stdexcept>

using namespace std;

vector<string> read_fasta(const string& path) {
    ifstream file(path);

    if (!file)
        throw runtime_error("Cannot open FASTA");

    vector<string> records;
    string line;

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        if (line.empty())
            continue;

        if (line[0] == '>')
            records.emplace_back();
        else {
            if (records.empty())
                throw runtime_error("Invalid FASTA");

            records.back() += line;
        }
    }

    return records;
}

struct Matrix {
    array<int, 256> index;
    vector<int> scores;
    int n;

    Matrix(const string& path) {
        ifstream file(path);
        string alphabet;

        if (!(file >> n >> alphabet) ||
            n <= 0 || n > 256 ||
            alphabet.size() != (size_t)n)
            throw runtime_error("Invalid matrix");

        index.fill(-1);
        scores.resize(n*n);

        for (int i = 0; i < n; i++)
            index[(unsigned char)alphabet[i]] = i;

        for (int& score : scores)
            if (!(file >> score))
                throw runtime_error("Incomplete matrix");
    }

    vector<int> encode(const string& s) const {
        vector<int> result;

        for (unsigned char c : s) {
            if (index[c] < 0)
                throw runtime_error("Invalid residue");

            result.push_back(index[c]);
        }

        return result;
    }
};

void align_eight(
    const vector<int>& q,
    const vector<vector<int>>& targets,
    const vector<int>& order,
    size_t start,
    const Matrix& matrix,
    int go,
    int ge,
    vector<int>& results
) {
    int lengths[8] = {};
    int max_len = 0;

    for (int lane = 0; lane < 8; lane++) {
        if (start + lane < order.size()) {
            lengths[lane] =
                targets[order[start+lane]].size();

            max_len = max(max_len, lengths[lane]);
        }
    }

    vector<int> packed((max_len+1)*8, 0);

    for (int lane = 0; lane < 8; lane++) {
        if (start + lane >= order.size())
            continue;

        const auto& target =
            targets[order[start+lane]];

        for (int j = 0; j < lengths[lane]; j++)
            packed[(j+1)*8+lane] = target[j];
    }

    vector<int> prev((max_len+1)*8, 0);
    vector<int> curr((max_len+1)*8, 0);
    vector<int> F((max_len+1)*8, -1000000000);

    __m256i zero = _mm256_setzero_si256();
    __m256i neg = _mm256_set1_epi32(-1000000000);
    __m256i open = _mm256_set1_epi32(go);
    __m256i extend = _mm256_set1_epi32(ge);

    __m256i best = zero;

    __m256i lens = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(lengths)
    );

    for (int residue : q) {

        __m256i E = neg;
        __m256i left = zero;
        __m256i diagonal = zero;

        const int* row =
            matrix.scores.data() + residue*matrix.n;

        for (int j = 1; j <= max_len; j++) {

            int offset = j*8;

            __m256i above = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(
                    prev.data()+offset
                )
            );

            __m256i old_f = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(
                    F.data()+offset
                )
            );

            E = _mm256_max_epi32(
                _mm256_sub_epi32(left, open),
                _mm256_sub_epi32(E, extend)
            );

            __m256i f = _mm256_max_epi32(
                _mm256_sub_epi32(above, open),
                _mm256_sub_epi32(old_f, extend)
            );

            __m256i indices = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(
                    packed.data()+offset
                )
            );

            __m256i substitution =
                _mm256_i32gather_epi32(
                    row, indices, 4
                );

            __m256i h = _mm256_max_epi32(
                zero,
                _mm256_add_epi32(
                    diagonal, substitution
                )
            );

            h = _mm256_max_epi32(h, E);
            h = _mm256_max_epi32(h, f);

            __m256i valid = _mm256_cmpgt_epi32(
                lens,
                _mm256_set1_epi32(j-1)
            );

            h = _mm256_and_si256(h, valid);

            best = _mm256_max_epi32(best, h);

            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(
                    curr.data()+offset
                ), h
            );

            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(
                    F.data()+offset
                ), f
            );

            diagonal = above;
            left = h;
        }

        swap(prev, curr);
    }

    int final_scores[8];

    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(final_scores),
        best
    );

    for (int lane = 0; lane < 8; lane++)
        if (start+lane < order.size())
            results[order[start+lane]] =
                final_scores[lane];
}

int main(int argc, char** argv) {
    if (argc != 6) {
        cerr << "Usage: QUERY DB MATRIX OPEN EXTEND\n";
        return 1;
    }

    try {
        auto queries = read_fasta(argv[1]);
        auto database = read_fasta(argv[2]);

        if (queries.size() != 1 || database.empty())
            throw runtime_error("Invalid input");

        Matrix matrix(argv[3]);

        int go = stoi(argv[4]);
        int ge = stoi(argv[5]);

        if (go < ge || ge <= 0)
            throw runtime_error("Invalid gap penalties");

        auto query = matrix.encode(queries[0]);

        vector<vector<int>> targets;
        vector<int> order;
        long long cells = 0;

        for (size_t i = 0; i < database.size(); i++) {
            targets.push_back(
                matrix.encode(database[i])
            );

            order.push_back(i);

            cells += (long long)query.size()
                   * database[i].size();
        }

        vector<int> results(database.size(), 0);

        auto start = chrono::steady_clock::now();

        stable_sort(
            order.begin(), order.end(),
            [&](int a, int b) {
                return targets[a].size()
                     < targets[b].size();
            }
        );

        for (size_t i = 0; i < order.size(); i += 8)
            align_eight(
                query, targets, order,
                i, matrix, go, ge, results
            );

        double elapsed = chrono::duration<double>(
            chrono::steady_clock::now()-start
        ).count();

        cout << fixed << setprecision(9);
        cout << "TIME," << elapsed << "\n";
        cout << "GCUPS,"
             << cells/(elapsed*1e9) << "\n";
        cout << "CELLS," << cells << "\n";

        for (size_t i = 0; i < results.size(); i++)
            cout << "SCORE," << i << ","
                 << results[i] << "\n";

    } catch (const exception& e) {
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
