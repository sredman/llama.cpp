#include "llama-moe-cache-ram.h"

#include <algorithm>

namespace {

// the arena regions are laid out 64-byte aligned, the pinned host buffers behind them want it
constexpr size_t MOE_RAM_ALIGN = 64;

size_t moe_ram_align_up(size_t v) {
    return (v + MOE_RAM_ALIGN - 1) / MOE_RAM_ALIGN * MOE_RAM_ALIGN;
}

} // namespace

void moe_ram_store::init(int32_t n_expert, int32_t n_layer, size_t budget, const std::vector<group_spec> & specs) {
    this->n_expert = n_expert;
    this->n_layer  = n_layer;
    this->budget   = budget;
    this->used     = 0;
    groups.clear();
    group_of_key.assign((size_t) std::max<int32_t>(0, n_layer)*std::max<int32_t>(0, n_expert), -1);
    slot_of_key.assign(group_of_key.size(), -1);

    // the total bytes of the experts of every group, the denominator of the proportional split
    uint64_t sum_total = 0;
    for (const auto & spec : specs) {
        sum_total += (uint64_t) spec.layers.size() * (uint64_t) n_expert * spec.expert_bytes;
    }

    size_t cursor = 0;
    for (const auto & spec : specs) {
        group g;
        g.layers       = spec.layers;
        g.expert_bytes = spec.expert_bytes;
        g.base         = moe_ram_align_up(cursor);

        // the group's share of the budget, in slots: the expert bytes cancel out of
        // share/expert_bytes, leaving budget * layers * n_expert / sum_total, which cannot overflow
        const uint64_t n_possible = (uint64_t) spec.layers.size() * (uint64_t) n_expert;
        uint64_t n_slots = 0;
        if (sum_total > 0 && spec.expert_bytes > 0) {
            n_slots = (uint64_t) budget * n_possible / sum_total;
            if (n_slots > n_possible) {
                n_slots = n_possible;
            }
        }
        g.n_slots = (size_t) n_slots;

        cursor = g.base + g.n_slots * g.expert_bytes;

        g.prev.assign(g.n_slots, -1);
        g.next.assign(g.n_slots, -1);
        g.key_of.assign(g.n_slots, -1);
        g.state.assign(g.n_slots, state_empty);
        g.in_vram.assign(g.n_slots, 0);
        groups.push_back(std::move(g));
    }

    // map every expert key to its group
    for (size_t ig = 0; ig < groups.size(); ++ig) {
        for (int32_t il : groups[ig].layers) {
            if (il < 0 || il >= n_layer) {
                continue;
            }
            for (int32_t e = 0; e < n_expert; ++e) {
                group_of_key[(size_t) il*n_expert + e] = (int32_t) ig;
            }
        }
    }
}

int32_t moe_ram_store::group_of(int32_t key) const {
    if (key < 0 || (size_t) key >= group_of_key.size()) {
        return -1;
    }
    return group_of_key[key];
}

int32_t moe_ram_store::slot_of(int32_t key) const {
    if (key < 0 || (size_t) key >= slot_of_key.size()) {
        return -1;
    }
    return slot_of_key[key];
}

int8_t moe_ram_store::state_of(int32_t key) const {
    const int32_t s = slot_of(key);
    if (s < 0) {
        return state_empty;
    }
    return groups[group_of(key)].state[s];
}

const uint8_t * moe_ram_store::ptr(int32_t key, const uint8_t * arena) const {
    const int32_t s = slot_of(key);
    if (s < 0) {
        return nullptr;
    }
    const group & g = groups[group_of(key)];
    return arena + g.base + (size_t) s * g.expert_bytes;
}

void moe_ram_store::touch(int32_t key) {
    const int32_t s = slot_of(key);
    if (s < 0) {
        return;
    }
    const int32_t ig = group_of(key);
    unlink(ig, s);
    link_mru(ig, s);
}

void moe_ram_store::set_in_vram(int32_t key, bool v) {
    const int32_t s = slot_of(key);
    if (s < 0) {
        return;
    }
    groups[group_of(key)].in_vram[s] = v ? 1 : 0;
}

int32_t moe_ram_store::reserve(int32_t key) {
    const int32_t ig = group_of(key);
    if (ig < 0) {
        return -1;
    }
    group & g = groups[ig];
    if (g.n_slots == 0) {
        return -1;
    }

    // idempotent for an expert already held, which keeps its slot
    const int32_t held = slot_of(key);
    if (held >= 0) {
        return held;
    }

    int32_t s = -1;
    // prefer an empty slot
    for (int32_t i = 0; i < (int32_t) g.n_slots; ++i) {
        if (g.state[i] == state_empty) {
            s = i;
            break;
        }
    }
    if (s < 0) {
        // otherwise evict the experts resident in the device cache first, their RAM copy being redundant,
        // the least recently used of them first; pending and promoting slots are never victims
        for (int32_t i = g.head; i >= 0; i = g.next[i]) {
            if (g.state[i] == state_active && g.in_vram[i]) {
                s = i;
                break;
            }
        }
        // with none resident the plain LRU applies over the remaining active slots
        if (s < 0) {
            for (int32_t i = g.head; i >= 0; i = g.next[i]) {
                if (g.state[i] == state_active) {
                    s = i;
                    break;
                }
            }
        }
        if (s < 0) {
            // every slot is in flight: nothing may be overwritten right now
            return -1;
        }
        free_slot(ig, s);
    }

    g.key_of[s]       = key;
    g.state[s]        = state_pending;
    g.in_vram[s]      = 0;
    g.n_used++;
    used += g.expert_bytes;
    slot_of_key[key]  = s;
    link_mru(ig, s);
    return s;
}

void moe_ram_store::activate(int32_t key) {
    const int32_t s = slot_of(key);
    if (s < 0) {
        return;
    }
    group & g = groups[group_of(key)];
    if (g.state[s] == state_pending) {
        g.state[s] = state_active;
    }
}

void moe_ram_store::cancel(int32_t key) {
    const int32_t s = slot_of(key);
    if (s < 0) {
        return;
    }
    const int32_t ig = group_of(key);
    if (groups[ig].state[s] == state_pending) {
        free_slot(ig, s);
    }
}

void moe_ram_store::begin_promote(int32_t key) {
    const int32_t s = slot_of(key);
    if (s < 0) {
        return;
    }
    group & g = groups[group_of(key)];
    if (g.state[s] == state_active) {
        g.state[s] = state_promoting;
    }
}

void moe_ram_store::end_promote(int32_t key) {
    const int32_t s = slot_of(key);
    if (s < 0) {
        return;
    }
    const int32_t ig = group_of(key);
    if (groups[ig].state[s] == state_promoting) {
        // the promotion is done: the expert lives in the device cache as well, the slot stays held
        groups[ig].state[s] = state_active;
        touch(key);
    }
}

void moe_ram_store::unlink(int32_t ig, int32_t s) {
    group & g = groups[ig];
    const int32_t p = g.prev[s];
    const int32_t n = g.next[s];
    if (p >= 0) {
        g.next[p] = n;
    } else {
        g.head = n;
    }
    if (n >= 0) {
        g.prev[n] = p;
    } else {
        g.tail = p;
    }
    g.prev[s] = -1;
    g.next[s] = -1;
}

void moe_ram_store::link_mru(int32_t ig, int32_t s) {
    group & g = groups[ig];
    const int32_t t = g.tail;
    g.prev[s] = t;
    g.next[s] = -1;
    if (t >= 0) {
        g.next[t] = s;
    } else {
        g.head = s;
    }
    g.tail = s;
}

void moe_ram_store::free_slot(int32_t ig, int32_t s) {
    group & g = groups[ig];
    const int32_t key = g.key_of[s];
    unlink(ig, s);
    g.key_of[s]      = -1;
    g.state[s]       = state_empty;
    g.in_vram[s]     = 0;
    g.n_used--;
    used -= g.expert_bytes;
    if (key >= 0) {
        slot_of_key[key] = -1;
    }
}