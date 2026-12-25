/* pred_draft_test.cpp -- the TokenSeq c span (OpenAI `prediction` as draft material).
 * Standalone: ngram.cpp + these headers, no engine fixture. Build:
 *   cl /std:c++20 /EHsc /Icore\sched tests\pred_draft_test.cpp core\sched\ngram.cpp
 */
#include "suffix.h"

#include <cstdio>
#include <vector>

using namespace rad;

static int failures = 0;
#define CHECK(x)                                                            \
    do {                                                                    \
        if (!(x)) {                                                         \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);        \
            ++failures;                                                     \
        }                                                                   \
    } while (0)

/* Two-segment behavior must be untouched: a | (no c) | b. */
static void test_two_segment_regression() {
    std::vector<int32_t> a{1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5, 9};
    TokenSeq s{a.data(), (int64_t)a.size(), nullptr, 0};
    CHECK(s.size() == 12);
    CHECK(s[0] == 1 && s[11] == 9);
    NgramIndex ix;
    int32_t out[8];
    const int n = ix.propose(s, 3, 6, 4, out);
    /* The last six tokens occurred once before, at the start: the proposal continues with what
     * followed that occurrence. */
    CHECK(n == 4);
    CHECK(out[0] == 1 && out[1] == 2 && out[2] == 3 && out[3] == 4);
}

/* A prediction span sits between prompt and output: a match in the prompt may run past the prompt
 * into the prediction text, and a tail that matches inside the prediction drafts from it. */
static void test_prediction_span() {
    std::vector<int32_t> prompt{10, 11, 12, 13, 14};
    /* The prediction is a completion the client expects: 11,12,13,14 -> 99,98,97,96. */
    std::vector<int32_t> pred{11, 12, 13, 14, 99, 98, 97, 96};
    /* Output so far ends in 11,12,13,14, which recurs inside the prediction; the proposal must
     * continue from the prediction's own follower tokens. */
    std::vector<int32_t> output{20, 21, 11, 12, 13, 14};
    TokenSeq s{prompt.data(), (int64_t)prompt.size(), output.data(), (int64_t)output.size(),
               pred.data(), (int64_t)pred.size()};
    CHECK(s.size() == 5 + 8 + 6);
    CHECK(s[5] == 11 && s[8] == 14 && s[9] == 99);  /* the c span follows the prompt */
    NgramIndex ix;
    int32_t out[8];
    int match = 0;
    const int n = ix.propose(s, 4, 6, 4, out, &match, 64);
    CHECK(n == 4);
    CHECK(out[0] == 99 && out[1] == 98 && out[2] == 97 && out[3] == 96);
}

/* The suffix chain scores across the c span too: the tail matches inside the prediction. */
static void test_suffix_span() {
    std::vector<int32_t> prompt{5, 6, 7, 8, 9};
    std::vector<int32_t> pred{1, 2, 6, 7, 40, 41, 42, 43};
    std::vector<int32_t> output{1, 2, 6, 7};
    TokenSeq s{prompt.data(), (int64_t)prompt.size(), output.data(), (int64_t)output.size(),
               pred.data(), (int64_t)pred.size()};
    SuffixIndex sx;
    int32_t out[16];
    /* The tail 1,2,6,7 recurs only inside the prediction span; the chain must continue from its
     * followers (40,41,42,43), which the pure prompt could never have proposed. */
    const SuffixIndex::Out o = sx.propose(s, 1, 4, 4, 0.0f, out);
    CHECK(o.n >= 1);
    CHECK(o.expect > 0.0f);
    CHECK(out[0] == 40);
}

/* Indexing stays incremental while the output grows under a fixed c span: positions before the
 * output must not move (the scheduler indexes each committed chunk). */
static void test_incremental_stable() {
    std::vector<int32_t> prompt{1, 2, 3, 4, 5, 6};
    std::vector<int32_t> pred{3, 4, 5, 6, 70, 71, 72, 73};
    std::vector<int32_t> output;
    output.reserve(64);   /* stable data(): the view is built once and nb updates as it grows */
    TokenSeq s{prompt.data(), (int64_t)prompt.size(), output.data(), (int64_t)output.size(),
               pred.data(), (int64_t)pred.size()};
    NgramIndex ix;
    ix.index(s, 4, 6, s.size() - 1);          /* prompt + prediction indexed */
    const int64_t before = ix.indexed();
    for (int32_t t : {9, 3, 4, 5, 6}) {       /* committed tokens arrive one at a time */
        output.push_back(t);
        s.nb = (int64_t)output.size();
        ix.index(s, 4, 6, s.size() - 1);
    }
    CHECK(ix.indexed() >= before);
    int32_t out[8];
    /* The tail 3,4,5,6 recurs inside the prediction: the proposal runs on from its followers. */
    const int n = ix.propose(s, 4, 6, 4, out);
    CHECK(n == 4);
    CHECK(out[0] == 70 && out[1] == 71 && out[2] == 72 && out[3] == 73);
}

int main() {
    test_two_segment_regression();
    test_prediction_span();
    test_suffix_span();
    test_incremental_stable();
    if (failures) {
        std::printf("%d FAILURES\n", failures);
        return 1;
    }
    std::printf("pred_draft_test: all checks passed\n");
    return 0;
}
