/* early_tiering.h -- move a pipelined model/sampler pair's single placement tick
 * to the model release. The scheduler controls eligibility. Each rank owns its
 * own pairing state, used only between two join barriers. */
#pragma once
#include "rad_runtime.h"

namespace rad {

class EarlyTiering {
public:
    static bool eligible(const RadBatch& b, int tp) {
        return tp == 6 && b.phase == RAD_PHASE_DECODE && b.n_seq == 1 &&
               b.n_tok > 0 && b.n_tok <= 16 && b.n_out > 0 &&
               !b.enc && !b.n_mm_rows && !b.n_bidi && !b.score_only && !b.draft_pass;
    }

    static bool ready(int trunk, int routes, bool heat, bool dma) {
        return trunk == 40 && routes == 43 && heat && dma;
    }

    /* Consume on the very next release. An unrelated model or a different step
     * cannot suppress a later sampler's tick, even if its step number recurs. */
    bool take(int step, bool sampler) {
        const bool paired = pending_ && sampler && step == step_;
        pending_ = false;
        return paired;
    }

    void arm(int step) {
        step_ = step;
        pending_ = true;
    }

private:
    int step_ = 0;
    bool pending_ = false;
};

}  /* namespace rad */
