# The V100, for whoever writes programs for it

Each guide links to a source index with titles, publishers and links to the original documents. A figure says whether the maker states it, somebody measured it, or it is worked out. Collected on 28 December 2026.

| Page | Read it before you |
|---|---|
| [architecture.md](architecture.md) | lay out memory, tiles or caches: what is in the chip, what a load costs |
| [kernels.md](kernels.md) | write or change a kernel for `sm_70`: tensor cores, flags and barriers, recorded rounds, the compiler |
| [nvlink.md](nvlink.md) | let cards of one board work together |
| [pcie-pex.md](pcie-pex.md) | move anything between boards or to the host |
| [memory-clock.md](memory-clock.md) | touch, compare or explain a memory clock. The engine leaves clocks and power to the operator |
| [kernel-agents.md](kernel-agents.md) | choose the next kernel, or direct agents who write one: what others measured, which of their ideas are open here |

## Worth knowing by heart

**The chip.** 80 units (SM) of 8 tensor cores. One tensor step on half precision multiplies four separate 8 x 8 x 4 blocks at once. A result of one FMA can be used four cycles later. L1 and shared memory are one block of 128 KB a unit; more than 48 KB of shared memory has to be asked for, 96 KB is the most.

**Memory.** At 877.5 MHz the maker's peak is 899 GB/s, and 868 were read; at 1,053 MHz the peak is 1,078. L1 answers in 28 cycles, L2 in about 193, memory in about 375. The bus moves at least 32 bytes.

**Links.** Six links of 25 GB/s each way. Which pairs of cards have two links and which have one depends on the board: look before you give a card its part. Peers were seen to send up to 256 bytes at a time in steps of 32; one double pair moved 48 GB/s one way.

**PCIe.** Eight lanes of the third generation carry 7.9 GB/s each way before packets. On one twelve-card machine larger copies between two boards arrived damaged; in pieces of 64 KB 31 billion words arrived whole.

**Flags.** Between cards a flag is written after its data and with a fence for the whole system. That one queue waits for another is unknown to the driver unless an event says so.

**Clocks.** The power limit decides more than the memory clock once the units work hard: from 150 to 200 W a prompt was read 13.7 % faster, writing changed by less than 2 %. A card that passes five minutes of a memory test can still fail under a server; wrong values can come without a counted error, so every word is compared.

**How long it lasts.** CUDA 12.x is the last that builds for the V100, driver branch 580 the last that runs it, kept until June 2028.

## What nobody has written down

How addresses are distributed over the banks of memory, some latencies, and how many queues truly run beside each other. Each page ends with its open questions and a way to find out.
