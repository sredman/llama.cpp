#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// The host RAM tier of the MoE cache: an LRU store of whole experts between the device cache and the model files.
// One group mirrors one device cache group, the layers of one device sharing an expert tensor layout; a slot holds
// the bytes of one expert across the expert tensors of the group (scales included in expert_bytes), like the device
// banks do. The arena is one host buffer owned by the cache, pinned when the device offers one; the store hands out
// the offsets of the slots inside it and never exceeds the budget.
//
// Slot states: empty, active (resident, promotable), pending (a GPU eviction is downloading into it),
// promoting (an upload to the device is reading it). Pending and promoting slots are never eviction victims,
// so the bytes of an expert in flight are never overwritten. An expert may live in both tiers at once: a
// promotion copies its bytes to the device and keeps the RAM copy, and an eviction that leaves the device
// cache brings the bytes back only when the RAM tier does not hold them yet.
//
// Eviction order of a full group: the experts resident in the device cache go first, their RAM copy being
// redundant, the least recently used of them first; only when none is resident does the plain LRU apply.
// The cache tells the store which experts are resident on the device with set_in_vram.
struct moe_ram_store {
    struct group_spec {
        std::vector<int32_t> layers; // the layers whose experts this group stores
        size_t expert_bytes;         // bytes of one expert across the group's expert tensors, scales included
    };

    static constexpr int8_t state_empty     = 0;
    static constexpr int8_t state_active    = 1;
    static constexpr int8_t state_pending   = 2;
    static constexpr int8_t state_promoting = 3;

    struct group {
        std::vector<int32_t> layers; // the layers whose experts this group stores
        size_t expert_bytes = 0;
        size_t base         = 0;   // offset of the group's region in the arena
        size_t n_slots      = 0;   // 0 when the budget share is below one expert: the group is not kept in RAM
        int32_t head = -1;         // LRU over the held slots, the head is the least recently used end
        int32_t tail = -1;
        std::vector<int32_t> prev;    // [n_slots] -1 at the ends
        std::vector<int32_t> next;    // [n_slots]
        std::vector<int32_t> key_of;  // [n_slots] key of the expert, -1 when empty
        std::vector<int8_t>  state;   // [n_slots] state_empty/active/pending/promoting
        std::vector<int8_t>  in_vram; // [n_slots] the expert's bytes also sit in the device cache
        int32_t n_used = 0;           // slots that are held
    };

    int32_t  n_expert   = 0; // experts per layer, for the keys
    int32_t  n_layer    = 0;
    size_t   budget     = 0;
    size_t   used       = 0; // bytes held by the groups
    std::vector<group> groups;

    // the budget is split among the groups by their expert bytes, like the device banks are split by their hosts
    // bytes; a group whose share is below one expert gets no slots and is not kept in RAM
    void init(int32_t n_expert, int32_t n_layer, size_t budget, const std::vector<group_spec> & specs);

    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }

    // the group of the expert's key, -1 if no group holds that layer
    int32_t group_of(int32_t key) const;

    // the slot of the expert, -1 if the store does not hold it; the recency is not updated
    int32_t slot_of(int32_t key) const;

    // true while the store counts the expert: pending, active or promoting
    bool holds(int32_t key) const { return slot_of(key) >= 0; }

    int8_t state_of(int32_t key) const;

    // the arena address of the expert's bytes, nullptr if the store does not hold it
    const uint8_t * ptr(int32_t key, const uint8_t * arena) const;

    // move the expert to the most recently used end, no-op when not held
    void touch(int32_t key);

    // the cache reports that the expert's bytes are (or stopped being) resident in the device cache, for the
    // eviction order; no-op when not held
    void set_in_vram(int32_t key, bool v);

    // reserve a slot for the expert, for a GPU eviction downloading into it or a promotion keeping its copy;
    // idempotent for an expert already held, which keeps its slot. When the group is full it evicts the device
    // resident experts first, least recently used first, and otherwise the least recently used active slot;
    // pending and promoting slots are never victims. Returns the slot, or -1 when no slot can be had right
    // now, in which case nothing was evicted and the caller must not assume the expert is kept.
    int32_t reserve(int32_t key);

    // the pending download of the expert is done, it becomes active
    void activate(int32_t key);

    // the download failed or was dropped, the slot goes back to empty
    void cancel(int32_t key);

    // the expert starts uploading to the device, the slot stays held until end_promote
    void begin_promote(int32_t key);

    // the upload is done, the expert belongs to the device cache as well and the slot stays held as active
    void end_promote(int32_t key);

    // the bytes held by the groups, never above the budget
    size_t used_bytes() const { return used; }

private:
    std::vector<int32_t> group_of_key; // [n_layer*n_expert] the group of the key, -1 when none
    std::vector<int32_t> slot_of_key;  // [n_layer*n_expert] the slot of the held key within its group, -1 when not held
    void unlink(int32_t ig, int32_t s);
    void link_mru(int32_t ig, int32_t s);
    void free_slot(int32_t ig, int32_t s);
};