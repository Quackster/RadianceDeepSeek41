#pragma once
#include <algorithm>
#include <cstdint>

namespace rad {

// Count conditional successes, rather than treating every position after
// the first rejection as a miss. The slot may outlive the request.
struct DSparkHistory {
    uint64_t owner = 0;
    int samples = 0;
    double reached[3]{}, taken[3]{};

    void observe(uint64_t seq, int offered, int accepted) {
        if (offered < 1 || offered > 5 || accepted < 0 || accepted > offered) return;
        if (owner != seq) {
            *this = {};
            owner = seq;
        }
        for (int i = 0; i < 3; ++i) {
            reached[i] = .96 * reached[i] + (i < offered && i <= accepted);
            taken[i] = .96 * taken[i] + (i < accepted);
        }
        samples = std::min(samples + 1, 4);
    }

    double estimate(uint64_t seq, int i, double prior, double weight) const {
        if (seq != owner || samples < 4) return prior;
        return (taken[i] + weight * prior) / (reached[i] + weight);
    }
};

// Evaluate the expected number of committed tokens per unit of step
// time. Only previous verifications contribute to the estimate.
struct DSparkBatch {
    int count = 0;
    double tokens[3]{};
    int visits[3]{};

    void add(const DSparkHistory& history, uint64_t seq, bool greedy, int previous) {
        const double a = history.estimate(seq, 0, greedy ? .88 : .75, 4);
        const double b = history.estimate(seq, 1, .25 + .62 * a, 7);
        const double c = history.estimate(seq, 2, .11 + .78 * b, 9);
        tokens[0] += 1 + a;
        tokens[1] += 1 + a + a * b;
        tokens[2] += 1 + a + a * b * (1 + c);
        if (seq == history.owner && history.samples >= 4 && previous >= 1 && previous <= 3)
            ++visits[previous - 1];
        ++count;
    }

    int depth(int maximum) const {
        // Median decode step times in ms measured with the Flash 1214
        // block head on RX 9070 XT. Rows index sequences, not GPU ranks.
        // No estimate beyond eight requests or 24 verification rows.
        static constexpr double ms[9][3] = {
            {}, {}, {18.5, 18.7, 25.0}, {20.9, 28.0, 32.1}, {26.9, 32.4, 39.0},
            {31.3, 38.1, 49.9}, {34.8, 46.0, 55.8}, {37.9, 50.2, 0}, {43.0, 59.2, 0}
        };
        if (count < 2 || count > 8 || maximum < 2) return maximum;
        int chosen = 1;
        double best = -1;
        for (int i = 0; i < std::min(3, maximum); ++i) {
            if ((i + 2) * count > 24 || ms[count][i] <= 0) continue;
            // Keep the prevailing depth when gains are smaller than timing noise.
            const double keep = 2 * visits[i] > count ? 1.018 : 1.;
            const double rate = keep * tokens[i] / ms[count][i];
            if (rate > best) { chosen = i + 1; best = rate; }
        }
        return chosen;
    }
};
}  // namespace rad
