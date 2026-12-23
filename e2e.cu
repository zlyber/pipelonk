#include "E2E/opening.cuh"
#include <charconv>
#include <fstream>
#include <string_view>
#include <sstream>

static std::string proof_id(Example &v) {
    Transcript t = v.transcript;
    t.append("z2", v.commits[U]);
    t.append("aw", v.aw.witness);
    t.append("saw", v.saw.witness);
    t.append("table", v.at[T]);
    t.append("table_next", v.next[T]);
    unsigned char digest[32];
    SHA256(t.data.data(), t.data.size(), digest);
    std::ostringstream out;
    for (auto b : digest)
        out << std::hex << std::setw(2) << std::setfill('0') << int(b);
    return out.str();
}

// Run a Table 2 configuration. Only Example::prove() contributes to the median.
static void benchmark(const Plan &plan, int reps, const std::vector<Affine> &key,
                      const std::vector<F> &input, const unsigned char *digest,
                      std::string &reference) {
    std::cout << "logN=" << plan.logn << " budget_GiB=" << plan.gb << std::endl;
    auto start = Clock::now();
    Example v(plan, key.data(), input.data());
    std::cout << "setup_s=" << elapsed(start) << " arena_MiB=" << v.arena.bytes / MiB
              << " pinned_MiB=" << v.arena.host / MiB
              << " msm_tile_MiB=" << v.msm.m * sizeof(F) / MiB << std::endl;

    std::vector<double> times;
    for (int rep = 0; rep < reps; ++rep) {
        if (rep)
            v.reset(input.data());
        v.transcript.append("Pipelonk-demo-v1", digest, 64);
        v.transcript.append("N", val(input.size()));
        times.push_back(v.prove());
        v.verify();
        auto id = proof_id(v);
        if (reference.empty())
            reference = id;
        require(id == reference, "proof differs across repetitions or memory budgets");
        std::cout << "run=" << rep + 1 << " proof_s=" << times.back() << " wires_s=" << v.t1
                  << " lookup_s=" << v.t2 << " permutation_s=" << v.t3 << " quotient_s=" << v.t4
                  << " linear_open_s=" << v.t5 << " msm_count=" << v.commitments << std::endl;
    }
    std::sort(times.begin(), times.end());
    double median = (times[(reps - 1) / 2] + times[reps / 2]) / 2;
    std::cout << "logN=" << plan.logn << " budget_GiB=" << plan.gb << " median_s=" << median
              << " proof_sha256=" << reference << std::endl;
}

static int positive(std::string_view arg) {
    int value = 0;
    auto end = arg.data() + arg.size();
    auto result = std::from_chars(arg.data(), end, value);
    require(result.ec == std::errc{} && result.ptr == end && value > 0,
            "expected a positive integer, got " + std::string(arg));
    return value;
}

int main(int argc, char **argv) try {
    constexpr auto usage = "Usage: E2E --bench <logN> <GiB|all> [reps]\n"
                           "logN: 20, 22, 24 or 26. Default repetitions: 3.";
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }
    require((argc == 4 || argc == 5) && std::string_view(argv[1]) == "--bench", usage);
    int logn = positive(argv[2]);
    int gb = std::string_view(argv[3]) == "all" ? 0 : positive(argv[3]);
    int reps = argc == 5 ? positive(argv[4]) : 3;
    std::vector<Plan> plans;
    for (const auto &plan : table)
        if (plan.logn == logn && (!gb || plan.gb == gb))
            plans.push_back(plan);
    require(!plans.empty(), "unsupported Table 2 size or memory budget");

    auto start = Clock::now();
    size_t n = size_t(1) << logn;
    std::string path = std::string(INPUT_ROOT) + (logn <= 22   ? "/input.bin"
                                                  : logn == 24 ? "/input-24.bin"
                                                               : "/input-26.bin");
    std::vector<F> input(n);
    require(bool(std::ifstream(path, std::ios::binary)
                     .read(reinterpret_cast<char *>(input.data()), n * sizeof(F))),
            "missing or short input file " + path);
    unsigned char digest[64];
    SHA512(reinterpret_cast<const unsigned char *>(input.data()), n * sizeof(F), digest);
    std::vector<Affine> key(n);
    setup_srs(key.data(), n);
    std::cout << std::fixed << std::setprecision(6) << "input=" << path
              << " key_and_input_s=" << elapsed(start) << std::endl;
    std::string reference;
    for (const auto &plan : plans)
        benchmark(plan, reps, key, input, digest, reference);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "E2E: " << e.what() << '\n';
    return 1;
}
