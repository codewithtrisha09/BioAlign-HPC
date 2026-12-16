
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>

using namespace std;

int smith_waterman_affine(
    const string& query,
    const string& target,
    int match_score = 2,
    int mismatch_score = -1,
    int gap_open = 10,
    int gap_extend = 1
) {
    size_t m = query.size();
    size_t n = target.size();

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

            int score = (query[i - 1] == target[j - 1])
                        ? match_score
                        : mismatch_score;

            curr[j] = max({
                0,
                prev[j - 1] + score,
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

    if (argc != 3 && argc != 7) {
        cerr << "Usage: " << argv[0]
             << " QUERY TARGET [MATCH MISMATCH OPEN EXTEND]"
             << endl;
        return 1;
    }

    string query = argv[1];
    string target = argv[2];

    int match_score = 2;
    int mismatch_score = -1;
    int gap_open = 10;
    int gap_extend = 1;

    if (argc == 7) {
        match_score = stoi(argv[3]);
        mismatch_score = stoi(argv[4]);
        gap_open = stoi(argv[5]);
        gap_extend = stoi(argv[6]);
    }

    if (gap_open < gap_extend || gap_extend <= 0) {
        cerr << "Invalid gap penalties" << endl;
        return 1;
    }

    cout << smith_waterman_affine(
        query, target,
        match_score, mismatch_score,
        gap_open, gap_extend
    ) << endl;

    return 0;
}
