# How Ling-3.2-air is split across GPUs

Ling-3.2-air has 42 layers. Layers 0 and 1 have a dense feed-forward block; layers 2-41 route each token to 8 of 512
experts (plus one shared expert). 35 layers use linear attention (KDA: a fixed-size state, no KV cache) and 7 use MLA
attention (layers 5, 11, 17, 23, 29, 35, 41: a compressed KV cache of about 1.1 KB a token each).

## The rule

1. **GPU order.** GPUs without a display come first, then the ones with more memory. `--gpus 0,1` lists the
   candidates; `--no-auto-sort-gpus` keeps your order.
2. **Free memory decides.** At start the engine reads each GPU's free memory and gives each one a share of the 40
   routing layers in proportion to it. The first GPU also takes the two dense layers. A layer lives entirely on one
   GPU: its attention weights, its state or KV cache, its router and all 512 of its experts.
3. **One hand-off per boundary.** After a GPU's last layer, the token's hidden state (2,560 values, 10 KB) is copied
   to the next GPU. Without peer access (the case for an iGPU and a USB4 card) it goes through host memory.
4. **Ends.** The embedding lookup runs on the first GPU; the final norm, the output head and the MTP draft head run
   on the last one.
5. **By hand.** `LING_LAYER_SPLIT=a,b` gives the routing layers per GPU in that order (they must add up to 40; the
   engine says so if they do not).

## On the test machine

Radeon 8060S (Strix Halo, 64 GB of system memory, up to 48 GB of it usable by the GPU) and RX 7900 XT 20 GB on USB4,
Ling-3.2-air Maya-L (59 GB of weights):

```
            free at start   layers                      memory used
 GPU 1      53.6 GiB         0-30  (2 dense + 29 MoE)    40.7 of 53.9 GiB
 Radeon 8060S                26 KDA + 5 MLA
      |
      |  10 KB a token, through host memory (0.57 ms a token)
      v
 GPU 0      19.8 GiB        31-41  (11 MoE)              15.9 of 20.0 GiB
 RX 7900 XT                 9 KDA + 2 MLA
 (USB4)                     + output head, MTP head
```

Project Maya 1.1.83 split the routing layers evenly (20 and 20). The 7900 XT cannot hold 20 layers of experts, so
about 9.5 GiB of them stayed on the SSD and decode ran at about 10 tok/s. Splitting by free memory keeps every expert
in VRAM: 31 tok/s at the time, 44.7 now (64.2 with MTP drafting).

## Time per token

Decode, drafting off (before the stream fix that took 34.5 to 44.7 tok/s): 21.0 ms on the 8060S, 6.5 ms on the
7900 XT, 0.57 ms for the hand-off. A layer took about 0.6-0.7 ms on either GPU. The 8060S is limited by memory
bandwidth (KDA's six projections read 56 MB a layer); the 7900 XT, over USB4, by the fixed cost of each kernel. So
moving layers to the faster card saves little:

| Split (8060S / 7900 XT routing layers) | Decode |
|---|---|
| 29 / 11 (by free memory) | 34.7 tok/s |
| 27 / 13 | 33.9 tok/s |
| 26 / 14 (the 7900 XT out of memory) | 25.9 tok/s |

## Other machines

- **One GPU with enough memory** (a Strix Halo with 96-128 GB): no split and no hand-off.
- **A discrete card in a PCIe slot** instead of USB4: the hand-off and each kernel's fixed cost should be lower, so
  decode should be faster than here (not measured).
- **More than two GPUs:** the same rule, one hand-off per boundary.
- **A smaller file** (Maya-M 46 GB, Maya-S 37 GB): the same rule; with less to place, a larger share of the layers fits
  where the memory is.
