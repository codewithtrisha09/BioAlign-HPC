
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>
#include <fstream>
#include <string>
#include <stdexcept>
#include <iomanip>
#include <array>

using namespace std;

#define CUDA_CHECK(call) do {                         \
    cudaError_t err = (call);                         \
    if (err != cudaSuccess) {                         \
        cerr << cudaGetErrorString(err) << endl;      \
        exit(1);                                     \
    }                                                \
} while (0)

struct Record {
    string id;
    string sequence;
};

vector<Record> read_fasta(const string& path) {
    ifstream file(path);

    if (!file)
        throw runtime_error("Cannot open FASTA");

    vector<Record> records;
    string line;

    while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();

        if (line.empty())
            continue;

        if (line[0] == '>')
            records.push_back({line.substr(1), ""});
        else {
            if (records.empty())
                throw runtime_error("Invalid FASTA");

            records.back().sequence += line;
        }
    }

    return records;
}


__constant__ int constant_matrix[32 * 32];

__global__ void sw_affine_kernel(
    
    const int* query,
    int query_len,
    const int* targets,
    const int* offsets,
    const int* lengths,
    const int* matrix,
    int alphabet_size,
    int count,
    int stride,
    int gap_open,
    int gap_extend,
    int* workspace,
    int* results
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= count)
        return;

    int n = lengths[tid];
    int offset = offsets[tid];

    size_t base = tid;

    int* prev = workspace + base;
    int* curr = prev + (size_t)stride * count;
    int* F = curr + (size_t)stride * count;

    const int NEG_INF = -1000000000;

    for (int j = 0; j <= n; j++) {
        prev[((size_t)(j)) * count] = 0;
        curr[((size_t)(j)) * count] = 0;
        F[((size_t)(j)) * count] = NEG_INF;
    }

    int best = 0;

    for (int i = 1; i <= query_len; i++) {

        int E = NEG_INF;
        curr[((size_t)(0)) * count] = 0;

        for (int j = 1; j <= n; j++) {

            E = max(
                curr[((size_t)(j-1)) * count] - gap_open,
                E - gap_extend
            );

            F[((size_t)(j)) * count] = max(
                prev[((size_t)(j)) * count] - gap_open,
                F[((size_t)(j)) * count] - gap_extend
            );

            int substitution = constant_matrix[
                query[i-1] * alphabet_size +
                targets[offset+j-1]
            ];

            int h = max(
                0,
                prev[((size_t)(j-1)) * count] + substitution
            );

            h = max(h, E);
            h = max(h, F[((size_t)(j)) * count]);

            curr[((size_t)(j)) * count] = h;
            best = max(best, h);
        }

        int* temp = prev;
        prev = curr;
        curr = temp;
    }

    results[tid] = best;
}

int main(int argc, char** argv) {

    if (argc != 6 && argc != 7) {
        cerr << "Usage: QUERY_FASTA DATABASE_FASTA "
             << "MATRIX OPEN EXTEND\n";
        return 1;
    }

    try {
        auto queries = read_fasta(argv[1]);
        auto database = read_fasta(argv[2]);

        if (queries.size() != 1 || database.empty())
            throw runtime_error("Invalid input");

        ifstream matrix_file(argv[3]);

        int alphabet_size;
        string alphabet;

        if (!(matrix_file >> alphabet_size >> alphabet)
            || alphabet_size <= 0
            || alphabet_size > 256
            || alphabet.size() != (size_t)alphabet_size)
            throw runtime_error("Invalid matrix");

        vector<int> matrix(
            alphabet_size * alphabet_size
        );

        for (int& value : matrix) {
            if (!(matrix_file >> value))
                throw runtime_error("Incomplete matrix");
        }

        
        if (alphabet_size > 32)
            throw runtime_error(
                "Matrix exceeds constant-memory capacity"
            );

        CUDA_CHECK(cudaMemcpyToSymbol(
            constant_matrix,
            matrix.data(),
            matrix.size() * sizeof(int)
        ));

        array<int, 256> index;
    
        index.fill(-1);

        for (int i = 0; i < alphabet_size; i++)
            index[(unsigned char)alphabet[i]] = i;

        auto encode = [&](const string& seq) {
            vector<int> encoded;

            for (unsigned char c : seq) {
                if (index[c] < 0)
                    throw runtime_error("Invalid residue");

                encoded.push_back(index[c]);
            }

            return encoded;
        };

        auto query = encode(queries[0].sequence);

        if (query.empty())
            throw runtime_error("Empty query");

        
        vector<int> order(database.size());

        for (size_t i = 0; i < database.size(); i++)
            order[i] = i;

        stable_sort(
            order.begin(),
            order.end(),
            [&](int a, int b) {
                return database[a].sequence.size()
                     < database[b].sequence.size();
            }
        );

        vector<int> targets;
    
        vector<int> offsets;
        vector<int> lengths;

        int max_len = 0;
        long long cells = 0;

        
        for (int original_index : order) {
            const auto& record =
                database[original_index];
    
            auto seq = encode(record.sequence);

            if (seq.empty())
                throw runtime_error("Empty target");

            offsets.push_back((int)targets.size());
            lengths.push_back((int)seq.size());

            max_len = max(max_len, (int)seq.size());

            targets.insert(
                targets.end(), seq.begin(), seq.end()
            );

            cells += (long long)query.size() * seq.size();
        }

        int count = database.size();
        int stride = max_len + 1;

        int go = stoi(argv[4]);
        int ge = stoi(argv[5]);

        if (go < ge || ge <= 0)
            throw runtime_error("Invalid gap penalties");

        int *d_query, *d_targets, *d_offsets;
        int *d_lengths, *d_matrix, *d_results;
        int *d_workspace;

        size_t workspace_bytes =
            (size_t)count * 3 * stride * sizeof(int);

        size_t free_mem, total_mem;

        CUDA_CHECK(cudaMemGetInfo(&free_mem, &total_mem));

        if (workspace_bytes > free_mem / 2)
            throw runtime_error("Workspace too large");

        CUDA_CHECK(cudaMalloc(
            &d_query, query.size()*sizeof(int)));

        CUDA_CHECK(cudaMalloc(
            &d_targets, targets.size()*sizeof(int)));

        CUDA_CHECK(cudaMalloc(
            &d_offsets, count*sizeof(int)));

        CUDA_CHECK(cudaMalloc(
            &d_lengths, count*sizeof(int)));

        CUDA_CHECK(cudaMalloc(
            &d_matrix, matrix.size()*sizeof(int)));

        CUDA_CHECK(cudaMalloc(
            &d_results, count*sizeof(int)));

        CUDA_CHECK(cudaMalloc(
            &d_workspace, workspace_bytes));

        CUDA_CHECK(cudaMemcpy(
            d_query, query.data(),
            query.size()*sizeof(int),
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            d_targets, targets.data(),
            targets.size()*sizeof(int),
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            d_offsets, offsets.data(),
            count*sizeof(int),
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            d_lengths, lengths.data(),
            count*sizeof(int),
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            d_matrix, matrix.data(),
            matrix.size()*sizeof(int),
            cudaMemcpyHostToDevice));

        
        int threads = argc == 7
            ? stoi(argv[6]) : 128;

        if (threads != 32 &&
            threads != 64 &&
            threads != 128 &&
            threads != 256 &&
            threads != 512)
            throw runtime_error("Invalid block size");
    
        int blocks = (count + threads - 1) / threads;

        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        // Warm-up execution.
        sw_affine_kernel<<<blocks, threads>>>(
            d_query, query.size(),
            d_targets, d_offsets, d_lengths,
            d_matrix, alphabet_size,
            count, stride, go, ge,
            d_workspace, d_results
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(start));

        sw_affine_kernel<<<blocks, threads>>>(
            d_query, query.size(),
            d_targets, d_offsets, d_lengths,
            d_matrix, alphabet_size,
            count, stride, go, ge,
            d_workspace, d_results
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float milliseconds;

        CUDA_CHECK(cudaEventElapsedTime(
            &milliseconds, start, stop));

        vector<int> results(count);

        CUDA_CHECK(cudaMemcpy(
            results.data(), d_results,
            count*sizeof(int),
            cudaMemcpyDeviceToHost));

        double seconds = milliseconds / 1000.0;

        cout << fixed << setprecision(9);

        cout << "TIME," << seconds << "\n";
        cout << "GCUPS,"
             << (seconds > 0 ? cells/(seconds*1e9) : 0)
             << "\n";
        cout << "CELLS," << cells << "\n";
        cout << "WORKSPACE_BYTES,"
             << workspace_bytes << "\n";

        
        vector<int> original_results(count);

        for (int i = 0; i < count; i++)
            original_results[order[i]] = results[i];

        for (int i = 0; i < count; i++)
            cout << "SCORE," << i << ","
                 << original_results[i] << "\n";
    

        cudaFree(d_query);
        cudaFree(d_targets);
        cudaFree(d_offsets);
        cudaFree(d_lengths);
        cudaFree(d_matrix);
        cudaFree(d_results);
        cudaFree(d_workspace);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

    } catch (const exception& e) {
        cerr << e.what() << endl;
        return 1;
    }

    return 0;
}
