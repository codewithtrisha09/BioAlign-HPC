
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <fstream>
#include <stdexcept>
#include <array>

using namespace std;

struct ScoringMatrix {
    string alphabet;
    vector<vector<int>> scores;
    array<int, 256> index;

    explicit ScoringMatrix(const string& filename) {
        ifstream file(filename);

        if (!file)
            throw runtime_error("Cannot open scoring matrix");

        int n;

        if (!(file >> n >> alphabet) ||
            n <= 0 || n > 256 ||
            alphabet.size() != static_cast<size_t>(n))
            throw runtime_error("Invalid scoring matrix");

        index.fill(-1);
        scores.assign(n, vector<int>(n));

        for (int i = 0; i < n; i++) {
            index[static_cast<unsigned char>(alphabet[i])] = i;

            for (int j = 0; j < n; j++) {
                if (!(file >> scores[i][j]))
                    throw runtime_error("Incomplete scoring matrix");
            }
        }
    }

    vector<int> encode(const string& sequence) const {
        vector<int> encoded;

        for (unsigned char c : sequence) {
            if (index[c] == -1)
                throw runtime_error("Invalid sequence character");

            encoded.push_back(index[c]);
        }

        return encoded;
    }
};

int smith_waterman_protein(
    const string& query,
    const string& target,
    const ScoringMatrix& matrix,
    int gap_open,
    int gap_extend
) {
    auto q = matrix.encode(query);
    auto t = matrix.encode(target);

    size_t m = q.size();
    size_t n = t.size();

    const int NEG_INF = numeric_limits<int>::min() / 4;

    vector<int> prev(n + 1, 0);
    vector<int> curr(n + 1, 0);
    vector<int> F(n + 1, NEG_INF);

    int max_score = 0;

    for (size_t i = 1; i <= m; i++) {
        int E = NEG_INF;
        curr[0] = 0;

        for (size_t j = 1; j <= n; j++) {

            E = max(
                curr[j - 1] - gap_open,
                E - gap_extend
            );

            F[j] = max(
                prev[j] - gap_open,
                F[j] - gap_extend
            );

            int substitution =
                matrix.scores[q[i - 1]][t[j - 1]];

            curr[j] = max({
                0,
                prev[j - 1] + substitution,
                E,
                F[j]
            });

            max_score = max(max_score, curr[j]);
        }

        swap(prev, curr);
    }

    return max_score;
}

int main(int argc, char* argv[]) {
    if (argc != 6) {
        cerr << "Usage: QUERY TARGET MATRIX OPEN EXTEND\n";
        return 1;
    }

    try {
        ScoringMatrix matrix(argv[3]);

        int gap_open = stoi(argv[4]);
        int gap_extend = stoi(argv[5]);

        if (gap_open < gap_extend || gap_extend <= 0)
            throw runtime_error("Invalid gap penalties");

        cout << smith_waterman_protein(
            argv[1],
            argv[2],
            matrix,
            gap_open,
            gap_extend
        ) << endl;

    } catch (const exception& e) {
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
