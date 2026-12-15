// unit tests for the host RAM tier store of the MoE cache, see src/llama-moe-cache-ram.h

#include "llama-moe-cache-ram.h"

#undef NDEBUG // the assertions are the test, they must survive a Release build
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

static moe_ram_store::group_spec make_spec(std::vector<int32_t> layers, size_t expert_bytes) {
    moe_ram_store::group_spec s;
    s.layers       = std::move(layers);
    s.expert_bytes = expert_bytes;
    return s;
}

// the budget is split among the groups by their expert bytes, capped by what the group can hold
static void test_split() {
    moe_ram_store st;
    // g0: 4 layers x 2 experts x 100 B = 800 B of experts, g1: 2 layers x 2 experts x 50 B = 200 B
    const std::vector<moe_ram_store::group_spec> specs = { make_spec({0, 1, 2, 3}, 100), make_spec({4, 5}, 50) };

    st.init(2, 6, 1000, specs);
    // shares: g0 = 1000*800/1000 = 800 -> 8 slots, g1 = 1000*200/1000 = 200 -> 4 slots
    assert(st.groups.size() == 2);
    assert(st.groups[0].n_slots == 8);
    assert(st.groups[1].n_slots == 4);
    assert(st.groups[0].base % 64 == 0);
    assert(st.groups[1].base >= st.groups[0].base + st.groups[0].n_slots*st.groups[0].expert_bytes);
    assert(st.group_of(st.make_key(3, 1)) == 0);
    assert(st.group_of(st.make_key(5, 0)) == 1);
    assert(st.group_of(1000) == -1); // out of range of the keys

    // a budget above the expert bytes caps the groups at their possible slots
    st.init(2, 6, 100000, specs);
    assert(st.groups[0].n_slots == 8);  // 4 layers x 2 experts
    assert(st.groups[1].n_slots == 4);  // 2 layers x 2 experts

    // a group whose share is below one expert gets no slots
    st.init(8, 1, 50, { make_spec({0}, 100) });
    assert(st.groups[0].n_slots == 0);
    assert(st.reserve(st.make_key(0, 0)) == -1);
    assert(!st.holds(st.make_key(0, 0)));
    assert(st.ptr(st.make_key(0, 0), (const uint8_t *) 0x1000) == nullptr);
    assert(st.used_bytes() == 0);
    printf("test_split OK\n");
}

// with no residency flags set the least recently used active slot is the victim, touches move to the most recently used end
static void test_lru_eviction() {
    moe_ram_store st;
    st.init(8, 1, 400, { make_spec({0}, 100) }); // 4 slots of 100 B
    const int32_t k0 = st.make_key(0, 0);

    for (int32_t e = 0; e < 4; ++e) {
        assert(st.reserve(st.make_key(0, e)) >= 0);
        st.activate(st.make_key(0, e));
    }
    assert(st.used_bytes() == 400);
    assert(st.holds(k0));

    // full: reserving e4 evicts e0 into its slot
    const int32_t s0 = st.slot_of(k0);
    const int32_t s4 = st.reserve(st.make_key(0, 4));
    assert(s4 == s0);
    assert(!st.holds(k0));
    assert(st.holds(st.make_key(0, 4)));
    assert(st.used_bytes() == 400);

    // touch e1, then e5 evicts e2: e1 moved to the most recently used end
    st.touch(st.make_key(0, 1));
    const int32_t s2 = st.slot_of(st.make_key(0, 2));
    assert(st.reserve(st.make_key(0, 5)) == s2);
    assert(!st.holds(st.make_key(0, 2)));
    assert(st.holds(st.make_key(0, 1)));
    assert(st.used_bytes() == 400);
    printf("test_lru_eviction OK\n");
}

// a full store evicts the experts resident in the device cache first, their RAM copy is redundant,
// and among those the least recently used one; only when none is resident does the plain LRU apply
static void test_vram_resident_first() {
    moe_ram_store st;
    st.init(8, 1, 400, { make_spec({0}, 100) }); // 4 slots
    auto k = [&](int32_t e) { return st.make_key(0, e); };

    for (int32_t e = 0; e < 4; ++e) {
        st.reserve(k(e));
        st.activate(k(e));
    }
    // e0 is the overall LRU, e3 the newest; only e3 is resident in the device cache
    st.set_in_vram(k(3), true);
    const int32_t s3 = st.slot_of(k(3));
    assert(st.reserve(k(4)) == s3); // e3 goes first, e0 survives
    assert(!st.holds(k(3)));
    assert(st.holds(k(0)));
    assert(st.holds(k(4)));

    // two residents: the older of them, e1, goes before the newer e2
    st.set_in_vram(k(1), true);
    st.set_in_vram(k(2), true);
    const int32_t s1 = st.slot_of(k(1));
    assert(st.reserve(k(5)) == s1);
    assert(!st.holds(k(1)));
    assert(st.holds(k(2)));

    // with no resident expert left the plain LRU applies: e0 is the overall oldest
    st.set_in_vram(k(2), false);
    const int32_t s0 = st.slot_of(k(0));
    assert(st.reserve(k(6)) == s0);
    assert(!st.holds(k(0)));

    // a resident expert that is in flight is skipped as a victim, the plain LRU takes the next active slot
    st.set_in_vram(k(4), true);
    st.begin_promote(k(4));
    const int32_t s2 = st.slot_of(k(2));
    const int32_t s6 = st.reserve(k(7));
    assert(s6 == s2); // e2 goes by the plain LRU, the only resident expert is in flight
    assert(!st.holds(k(2)));
    assert(st.holds(k(4))); // the resident but promoting expert survives
    assert(st.used_bytes() <= 400);
    printf("test_vram_resident_first OK\n");
}

// pending and promoting slots are never victims, so bytes in flight are never overwritten
static void test_in_flight_not_victims() {
    moe_ram_store st;
    st.init(8, 1, 400, { make_spec({0}, 100) }); // 4 slots
    auto k = [&](int32_t e) { return st.make_key(0, e); };

    for (int32_t e = 0; e < 4; ++e) {
        st.reserve(k(e));
        st.activate(k(e));
    }
    const int32_t s4 = st.reserve(k(4)); // evicts e0, e4 is pending
    assert(st.state_of(k(4)) == moe_ram_store::state_pending);

    const int32_t s5 = st.reserve(k(5)); // skips the pending e4, evicts e1
    assert(s5 != s4);
    assert(!st.holds(k(1)));
    assert(st.holds(k(4)));

    st.activate(k(5));
    st.begin_promote(k(3)); // e3 promotes, its slot stays held
    const int32_t s6 = st.reserve(k(6)); // skips pending e4 and promoting e3, evicts e2
    assert(!st.holds(k(2)));
    assert(st.holds(k(3)));
    assert(st.holds(k(4)));
    assert(st.holds(k(6)));
    assert(s6 != s4 && s6 != s5);

    // when every slot is in flight there is no victim: reserve fails and nothing is evicted
    st.begin_promote(k(5));
    st.begin_promote(k(6));
    const int32_t s7 = st.reserve(k(7));
    assert(s7 == -1);
    assert(st.holds(k(4)) && st.holds(k(3)) && st.holds(k(5)) && st.holds(k(6)));
    printf("test_in_flight_not_victims OK\n");
}

// the lifecycle: reserve -> activate -> promote keeps the slot held (the expert now lives in both tiers),
// cancel drops a pending download, reserve is idempotent
static void test_lifecycle() {
    moe_ram_store st;
    st.init(8, 1, 200, { make_spec({0}, 100) }); // 2 slots
    auto k = [&](int32_t e) { return st.make_key(0, e); };

    // reserve is idempotent and keeps the slot
    const int32_t s0 = st.reserve(k(0));
    assert(s0 >= 0);
    assert(st.reserve(k(0)) == s0);
    assert(st.used_bytes() == 100);

    // cancel drops a pending download and frees the slot for the next one
    st.cancel(k(0));
    assert(!st.holds(k(0)));
    assert(st.reserve(k(1)) == s0);
    assert(st.used_bytes() == 100);

    // activate makes it promotable; a finished promotion leaves the slot held, the expert is resident twice
    st.activate(k(1));
    assert(st.state_of(k(1)) == moe_ram_store::state_active);
    st.begin_promote(k(1));
    assert(st.state_of(k(1)) == moe_ram_store::state_promoting);
    assert(st.holds(k(1)));
    st.end_promote(k(1));
    assert(st.state_of(k(1)) == moe_ram_store::state_active);
    assert(st.holds(k(1)));
    assert(st.used_bytes() == 100);
    assert(st.reserve(k(1)) == s0); // still held, same slot

    // the other slot fills up; with both held the next reserve evicts the least recently used
    st.reserve(k(0));
    st.activate(k(0));
    assert(st.used_bytes() == 200);
    assert(st.reserve(k(3)) >= 0); // full: e1 was linked first, it goes
    assert(!st.holds(k(1)));
    assert(st.holds(k(0)));
    assert(st.holds(k(3)));
    printf("test_lifecycle OK\n");
}

// ptr addresses the expert's bytes inside the arena, per group region and slot
static void test_ptr() {
    moe_ram_store st;
    const std::vector<moe_ram_store::group_spec> specs = { make_spec({0}, 100), make_spec({1}, 40) };
    st.init(2, 2, 1000, specs);

    uint8_t arena[4096];
    const int32_t k00 = st.make_key(0, 0);
    const int32_t k11 = st.make_key(1, 1);
    const int32_t s0  = st.reserve(k00);
    const int32_t s1  = st.reserve(k11);
    assert(s0 >= 0 && s1 >= 0);
    assert(st.ptr(k00, arena) == arena + st.groups[0].base + (size_t) s0*st.groups[0].expert_bytes);
    assert(st.ptr(k11, arena) == arena + st.groups[1].base + (size_t) s1*st.groups[1].expert_bytes);
    printf("test_ptr OK\n");
}

// random operations never exceed the budget, never hold one expert in two slots, and survive out-of-range keys
static void test_random_ops() {
    std::mt19937 rng(42);
    moe_ram_store st;
    // three groups of different sizes, a budget that forces evictions
    const std::vector<moe_ram_store::group_spec> specs = {
        make_spec({0, 1}, 100),
        make_spec({2}, 400),
        make_spec({3, 4}, 70),
    };
    st.init(8, 5, 1500, specs);
    assert(st.groups.size() == specs.size());

    std::uniform_int_distribution<int32_t> pick_group(0, 2);
    std::uniform_int_distribution<int32_t> pick_layer(0, 7);
    std::uniform_int_distribution<int32_t> pick_op(0, 9);

    for (int iter = 0; iter < 100000; ++iter) {
        const int32_t ig = pick_group(rng);
        const moe_ram_store::group & g = st.groups[ig];
        const int32_t op = pick_op(rng);
        // a key of this group, or a key no group holds; the layers above the model's are deliberate,
        // they exercise the out of range path every lookup has to survive
        int32_t key;
        if (op == 0 || g.layers.empty()) {
            key = st.make_key(pick_layer(rng), rng() % 8);
        } else {
            key = st.make_key(g.layers[rng() % g.layers.size()], rng() % 8);
        }

        switch (op % 10) {
            case 0: case 1: { // reserve
                st.reserve(key);
                break;
            }
            case 2: { // touch
                st.touch(key);
                break;
            }
            case 3: { // activate what is pending
                if (st.state_of(key) == moe_ram_store::state_pending) {
                    st.activate(key);
                }
                break;
            }
            case 4: { // cancel what is pending
                if (st.state_of(key) == moe_ram_store::state_pending) {
                    st.cancel(key);
                }
                break;
            }
            case 5: { // start promoting
                if (st.state_of(key) == moe_ram_store::state_active) {
                    st.begin_promote(key);
                }
                break;
            }
            case 6: { // finish promoting, the slot stays held
                if (st.state_of(key) == moe_ram_store::state_promoting) {
                    st.end_promote(key);
                }
                break;
            }
            case 7: case 8: { // track the device residency of the expert
                st.set_in_vram(key, op == 7);
                break;
            }
            default: { // reserve again, exercising the idempotent path
                st.reserve(key);
                break;
            }
        }

        // the budget is never exceeded
        assert(st.used_bytes() <= st.budget);

        // no expert is held in two slots
        for (size_t i = 0; i < st.groups.size(); ++i) {
            const moe_ram_store::group & gg = st.groups[i];
            for (int32_t s = 0; s < (int32_t) gg.n_slots; ++s) {
                if (gg.key_of[s] < 0) {
                    continue;
                }
                int32_t count = 0;
                for (size_t j = 0; j < st.groups.size(); ++j) {
                    for (int32_t t = 0; t < (int32_t) st.groups[j].n_slots; ++t) {
                        if (st.groups[j].key_of[t] == gg.key_of[s]) {
                            count++;
                        }
                    }
                }
                assert(count == 1);
            }
        }
    }
    printf("test_random_ops OK\n");
}

int main() {
    test_split();
    test_lru_eviction();
    test_vram_resident_first();
    test_in_flight_not_victims();
    test_lifecycle();
    test_ptr();
    test_random_ops();
    printf("all moe RAM store tests passed\n");
    return 0;
}