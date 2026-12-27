// Host harness for dory2_npu (no NPU): prefill token ids and print top-k logprobs.
// Usage: dory2_host_run <model.q4nx> <id,id,...> [topk=8]
#include "models/dory2/dory2_npu.hpp"
#include "tensor_utils/q4_npu_eXpress.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.q4nx ids [topk]\n", argv[0]); return 1; }
    int topk = argc > 3 ? atoi(argv[3]) : 8;
    std::vector<int> ids;
    { std::stringstream ss(argv[2]); std::string s; while (std::getline(ss, s, ',')) ids.push_back(atoi(s.c_str())); }
    Q4NX q4nx(argv[1]);
    LM_Config cfg;
    dory2_npu eng(cfg, nullptr, 4096);
    fprintf(stderr, "[dory2] loading weights...\n");
    eng.load_weights(q4nx);
    fprintf(stderr, "[dory2] prefill %zu tokens...\n", ids.size());
    buffer<bf16> logits = eng.prefill(ids, nullptr);
    if (logits.size() == 0) { fprintf(stderr, "empty logits\n"); return 2; }
    int V = (int)logits.size();
    double mx = -1e300; for (int i = 0; i < V; ++i) { double v = (double)logits[i]; if (v > mx) mx = v; }
    double sum = 0; for (int i = 0; i < V; ++i) sum += exp((double)logits[i] - mx);
    std::vector<int> idx(V); for (int i = 0; i < V; ++i) idx[i] = i;
    if (topk > V) topk = V;
    std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(), [&](int a, int b) { return (float)logits[a] > (float)logits[b]; });
    printf("tokens:"); for (int t : ids) printf(" %d", t); printf("\n");
    for (int k = 0; k < topk; ++k) { int id = idx[k]; printf("  %9.5f  %6d\n", (double)logits[id] - mx - log(sum), id); }
    return 0;
}
