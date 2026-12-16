
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <limits>
#include <iomanip>
#include <array>

using namespace std;

struct ScoringMatrix {
    array<int, 256> index;
    vector<vector<int>> scores;

    ScoringMatrix(const string& filename) {
        index.fill(-1);

        if (filename == "DNA") {
            string alphabet = "ACGT";
            scores.assign(4, vector<int>(4, -1));

            for (int i = 0; i < 4; i++) {
                index[(unsigned char)alphabet[i]] = i;
                scores[i][i] = 2;
            }
            return;
        }

        ifstream file(filename);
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

    int score(char a, char b) const {
        int x = index[(unsigned char)a];
        int y = index[(unsigned char)b];

        if (x < 0 || y < 0)
            throw runtime_error("Invalid sequence character");

        return scores[x][y];
    }
};

struct AlignmentResult {
    int score = 0;
    string aligned_query;
    string aligned_target;
    string midline;

    size_t query_start = 0;
    size_t query_end = 0;
    size_t target_start = 0;
    size_t target_end = 0;

    int matches = 0;
    int mismatches = 0;
    int gaps = 0;

    double identity = 0;
    double query_coverage = 0;
    double target_coverage = 0;
};

AlignmentResult align(
    const string& q,
    const string& t,
    const ScoringMatrix& matrix,
    int gap_open,
    int gap_extend
) {
    size_t m = q.size();
    size_t n = t.size();

    if (m == 0 || n == 0)
        return AlignmentResult{};

    // Prevent excessively large memory allocations.
    if (m > 5000 || n > 5000)
        throw runtime_error(
            "Traceback limited to 5000 residues per sequence"
        );

    const int NEG_INF =
        numeric_limits<int>::min() / 4;

    size_t cols = n + 1;
    size_t cells = (m + 1) * cols;

    vector<int> H(cells, 0);
    vector<int> E(cells, NEG_INF);
    vector<int> F(cells, NEG_INF);

    vector<unsigned char> TH(cells, 0);
    vector<unsigned char> TE(cells, 0);
    vector<unsigned char> TF(cells, 0);

    auto idx = [cols](size_t i, size_t j) {
        return i * cols + j;
    };

    int best = 0;
    size_t best_i = 0;
    size_t best_j = 0;

    for (size_t i = 1; i <= m; i++) {
        for (size_t j = 1; j <= n; j++) {

            size_t p = idx(i, j);

            int e_open = H[idx(i, j-1)] - gap_open;
            int e_extend = E[idx(i, j-1)] - gap_extend;

            E[p] = max(e_open, e_extend);
            TE[p] = (e_extend > e_open);

            int f_open = H[idx(i-1, j)] - gap_open;
            int f_extend = F[idx(i-1, j)] - gap_extend;

            F[p] = max(f_open, f_extend);
            TF[p] = (f_extend > f_open);

            int diagonal =
                H[idx(i-1, j-1)] +
                matrix.score(q[i-1], t[j-1]);

            H[p] = max({0, diagonal, E[p], F[p]});

            if (H[p] == 0)
                TH[p] = 0;
            else if (H[p] == diagonal)
                TH[p] = 1;
            else if (H[p] == E[p])
                TH[p] = 2;
            else
                TH[p] = 3;

            if (H[p] > best) {
                best = H[p];
                best_i = i;
                best_j = j;
            }
        }
    }

    AlignmentResult result;
    result.score = best;
    result.query_end = best_i;
    result.target_end = best_j;

    size_t i = best_i;
    size_t j = best_j;

    int state = 0;

    while (i > 0 && j > 0) {
        size_t p = idx(i, j);

        if (state == 0) {
            if (TH[p] == 0)
                break;

            if (TH[p] == 1) {
                result.aligned_query += q[i-1];
                result.aligned_target += t[j-1];
                i--;
                j--;
            }
            else if (TH[p] == 2)
                state = 1;
            else
                state = 2;
        }
        else if (state == 1) {
            result.aligned_query += '-';
            result.aligned_target += t[j-1];

            state = TE[p] ? 1 : 0;
            j--;
        }
        else {
            result.aligned_query += q[i-1];
            result.aligned_target += '-';

            state = TF[p] ? 2 : 0;
            i--;
        }
    }

    result.query_start = i;
    result.target_start = j;

    reverse(result.aligned_query.begin(),
            result.aligned_query.end());

    reverse(result.aligned_target.begin(),
            result.aligned_target.end());

    for (size_t k = 0;
         k < result.aligned_query.size(); k++) {

        char a = result.aligned_query[k];
        char b = result.aligned_target[k];

        if (a == '-' || b == '-') {
            result.gaps++;
            result.midline += ' ';
        }
        else if (a == b) {
            result.matches++;
            result.midline += '|';
        }
        else {
            result.mismatches++;
            result.midline +=
                matrix.score(a, b) > 0 ? '+' : '.';
        }
    }

    size_t length = result.aligned_query.size();

    if (length > 0)
        result.identity =
            100.0 * result.matches / length;

    result.query_coverage =
        100.0 * (result.query_end -
                 result.query_start) / m;

    result.target_coverage =
        100.0 * (result.target_end -
                 result.target_start) / n;

    return result;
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

        AlignmentResult r = align(
            argv[1], argv[2], matrix,
            gap_open, gap_extend
        );

        cout << fixed << setprecision(4);

        cout << "Score: " << r.score << "\n";
        cout << "Query: " << r.aligned_query << "\n";
        cout << "Midline: " << r.midline << "\n";
        cout << "Target: " << r.aligned_target << "\n";
        cout << "Matches: " << r.matches << "\n";
        cout << "Mismatches: " << r.mismatches << "\n";
        cout << "Gaps: " << r.gaps << "\n";
        cout << "Identity: " << r.identity << "\n";
        cout << "Query coverage: "
             << r.query_coverage << "\n";
        cout << "Target coverage: "
             << r.target_coverage << "\n";
        cout << "Query start: " << r.query_start << "\n";
        cout << "Query end: " << r.query_end << "\n";
        cout << "Target start: " << r.target_start << "\n";
        cout << "Target end: " << r.target_end << "\n";

    } catch (const exception& e) {
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
