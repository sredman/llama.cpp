# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`) or live on a device other than the one the layer is assigned to (`--moe-devices`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`, but not when they are mmap'd (the default). The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size. The CPU share applies only to the layers whose experts are in host memory: the misses of the experts on another device are always filled into the cache.

The cache reads its fills from the position of the tensor in the model file, never from host memory and never from the expert device. When none of the cached experts lives in a mapping (`-lm dio`, `-lm none`, or any load mode on a device that cannot mmap; a mapping elsewhere in the model, e.g. a lazily loaded tensor, does not count), every fill goes through direct I/O (`O_DIRECT` on Linux, unbuffered overlapped reads on Windows): 8 threads read into a ring of pinned slots (64 MiB per GPU) and upload each slot as soon as its read is done, so that the reads overlap the uploads. Under mmap the page cache serves most of the misses, and faulting pages in stays faster than reading the file, so direct I/O is used only when the mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit) or when the experts of a cached layer live on another device, which have no host copy to fall back on. The same reader serves the experts uploaded for large batches (prompt processing). Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. `LLAMA_MOE_CACHE_DIRECT_IO=0` turns direct I/O off, which also turns off the cache of the layers whose experts live on another device, `LLAMA_MOE_CACHE_DIRECT_IO=1` uses it whatever the model size. Direct I/O trades bandwidth for not staging the weights through host RAM: an NVMe SSD sustains about 4-7 GB/s against 50-90 GB/s for DDR. In one long session the cache uploaded about 850 GiB in total, roughly three minutes of SSD time spread over the whole run.

## Expert placement

`--moe-devices <dev[:MiB],..>` keeps the expert weights of whole layers on the named devices, for example `--moe-devices RPC0:4096`. Each device takes as many layers as fit in its budget, in the order given, and the experts that do not fit stay in host memory. The optional per-device capacity in MiB caps the budget, which matters when the reported free memory is shared system RAM, as with an APU.

The placed layers are cached when `--moe-cache-mib` is set and the expert device differs from the device of the layer: the cache keeps banks on the device of the layer, fills its hot experts from the model file with direct I/O, and the small batches compute the hits there. The large batches still compute on the device holding their weights, so that the scheduler does not copy the weights to another backend. The experts on the same device as the layer are not cached: filling the cache from the file would only add reads, with no compute to gain until the misses can be computed on the expert device. Host experts (`-cmoe`, `-ncmoe`, `-ot`) are unaffected.

With `--split-mode none`, `-ot` pointing at a device that is not in `--device` now adds that device as a device without layers, instead of dropping it.

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.
