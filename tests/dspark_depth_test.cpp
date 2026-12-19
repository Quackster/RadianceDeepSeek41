#include "rad_test.h"
#include "sched/dspark_depth.h"
using namespace rad;

TEST(conditional_history_tracks_only_reached_positions_and_resets_on_reuse) {
    DSparkHistory h;
    h.observe(12, 5, 1);
    REQUIRE_EQ(h.reached[0], 1.);
    REQUIRE_EQ(h.reached[1], 1.);
    REQUIRE_EQ(h.reached[2], 0.);
    REQUIRE_EQ(h.taken[0], 1.);
    REQUIRE_EQ(h.taken[1], 0.);
    h.observe(12, 0, 0);
    h.observe(12, 1, 2);
    REQUIRE_EQ(h.samples, 1);
    REQUIRE_EQ(h.estimate(12, 0, .5, 4), .5);
    for (int j = 0; j < 3; ++j) h.observe(12, 1, 1);
    REQUIRE(h.estimate(12, 0, .5, 4) > .5);
    REQUIRE_EQ(h.estimate(13, 0, .5, 4), .5);
    h.observe(13, 1, 0);
    REQUIRE_EQ(h.samples, 1);
    REQUIRE_EQ(h.taken[0], 0.);
}

TEST(depth_respects_user_ceiling_and_verification_rows) {
    DSparkHistory high, low;
    for (int i = 0; i < 100; ++i) {
        high.observe(1, 5, 5);
        low.observe(1, 5, 0);
    }
    DSparkBatch good, poor;
    for (int n = 1; n <= 9; ++n) {
        good.add(high, 1, true, 3);
        poor.add(low, 1, false, 1);
        for (int cap = 1; cap <= 5; ++cap) {
            const int k = good.depth(cap);
            REQUIRE(k >= 1 && k <= cap);
            if (n == 1 || n > 8) REQUIRE_EQ(k, cap);
            else REQUIRE((k + 1) * n <= 24);
        }
        if (n == 4) {
            REQUIRE_EQ(good.depth(5), 3);
            REQUIRE_EQ(poor.depth(5), 1);
        }
    }
}
RAD_TEST_MAIN()
