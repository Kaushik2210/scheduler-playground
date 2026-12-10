# How cuMAC's scheduler works, and how my playground differs

Source read: `cuMAC/README.md`, `cuMAC/src/4T4R/singleCellScheduler.cu` (802 lines, read in
the parts listed below), file listings of `cuMAC/src` and `cuMAC/examples`, and the first
section of `cuMAC/examples/ml/drlTrainingFramework/INTEGRATION.md`, from the `main` branch of
[NVIDIA/aerial-cuda-accelerated-ran](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
(Apache-2.0), read 2026-12-09.

**Not read:** the Gauss-Jordan matrix-inverse body, the other kernels (SVD precoding,
multi-cell, MU-MIMO, SRS, UE selection, cell association), the CPU reference implementation,
the host-side CUDA graph code, any test or benchmark. **Not run:** nothing in cuMAC (it needs
Ampere or newer). Nothing below is measured; "inferred" marks what I deduced from code I read.

## What is in cuMAC

README: "CUDA-based L2 scheduler acceleration over GPU", needs CUDA 12+, an Ampere-or-newer GPU,
CMake 3.18+ and HDF5 1.10. `cuMAC/src/4T4R/` has one `.cu` + CPU reference pair per module:
`roundRobinScheduler`, `singleCellScheduler`, `multiCellScheduler`, `multiCellUeSelection`,
`multiCellLayerSel`, `cellAssociation`, `mcsSelectionLUT`, `svdPrecoding`; `src/64T64R/` adds
MU-MIMO beamforming. `examples/` has a test program per module (`singleCellScheduler`,
`multiCellSchedulerUeSelection`, `multiCellMuMimoScheduler`, `multiCellSrsScheduler`, ...) plus
`examples/ml/` (AI-RAN cases, a DRL MCS-selection example, a DRL training framework).

So the three classics from Phase 5 are all there as GPU code: round robin has its own kernel
file, and the single-cell scheduler is proportional fair.

## The single-cell scheduler (what I read)

1. **The metric is PF, same shape as mine.** In every variant: `pfMetric = dataRate / avgRates[uIdx]`
   (`singleCellScheduler.cu` L223, L417, L579). That is my `rate / avg_tput`, i.e. beta = 1.
2. **But `dataRate` is far more expensive than my rate lookup.** It is
   `W * sum_j log2(1 / (sigma^2 * [C^-1]_jj))` over MMSE streams (L221, L412, L577), where each
   user's matrix `C` (nBsAnt x nBsAnt) is built from its channel estimate and inverted in
   shared memory by Gauss-Jordan elimination. My simulator hands the scheduler a finished
   rate; cuMAC computes the rate and the metric together. That is the main reason it is a GPU
   problem: users x PRB groups x a small matrix inverse each.
3. **Type 0 kernel (any user on any PRB group): one thread block per PRB group.** `blockIdx.x`
   is the PRB group (`allocSol[blockIdx.x * nCell + cellId] = maxi`, L245). Threads inside a
   block work on matrix entries of the users. Then **thread 0 alone** scans the metrics and
   picks the best user (L233-245). That scan is exactly my `np.argmax(axis=0)`, done per column
   by one thread. For hundreds of users that serial scan could matter; I have not measured it
   (inferred).
4. **Type 1 kernel (each user gets a contiguous PRB range): a different algorithm.** Every
   block writes its PF metrics for all users to global memory (`pfMetricArr`), then
   `cg::this_grid().sync()` waits for all blocks (a cooperative launch, around L604). Then **block 0
   alone** pads the array to a power of two, runs a **bitonic sort** of all (user, PRB-group)
   metrics (L613-633), and walks the sorted list with a sequential pass that gives each PRB
   group to the highest-metric user but only if it extends that user's current range by one
   neighbour (L640-675, the code calls it "sequential riding peaks"). The contiguity
   constraint (like NR resource allocation type 1) is why a plain per-column argmax is not
   enough there.
5. **Launch.** `setup()` picks the kernel by precoding scheme and allocation type (L690-710)
   and fills a CUDA-driver kernel-node description (`kernelNodeParamsDriver`, grid/block dims),
   so it is built to be launched as a node in a CUDA graph (inferred from that structure, I did
   not read the graph code). A fixed launch description avoids per-slot setup cost.

## What NVIDIA's ML example in cuMAC is for

`examples/ml/drlTrainingFramework` trains a deep-RL **MCS selector** (link adaptation) for
full-buffer downlink. Its integration guide says the system-level simulator "keeps owning the
radio and the scheduler" while the framework owns the MCS decision (outer-loop offset per user,
EESM/BLER scoring, reward). So the ML in cuMAC targets *link adaptation*, not the *who gets
which RB* decision I learn here. Two different problems; mine is closer to replacing the PF
metric, theirs to replacing OLLA/MCS selection. A natural capstone-sized step is to do both
in one loop.

## Mine vs cuMAC

| | cuMAC single-cell scheduler | scheduler-playground |
|---|---|---|
| Decision | per PRB group, best user by `rate / avg` | per RB, best user by metric (rate/avg, rate/avg^beta, or MLP) |
| Rate input | computed in-kernel from channel estimates via MMSE per stream | given: truncated Shannon of per-RB SNR |
| Antennas | nBsAnt x nUeAnt, multi-stream | single antenna |
| Allocation | type 0 (any) and type 1 (contiguous) | type 0 only |
| Cells | single and multi-cell | single cell, no interference |
| Parallelism | block per PRB group; sort + sequential pass for type 1 | NumPy argmax over an (N, M) matrix |
| Traffic | buffer-aware in the examples I saw listed | full buffer only |
| Learned part | DRL MCS selection (separate example) | MLP metric trained by evolution strategies |

## Next steps that would connect the two (untested ideas)

- Add the contiguity constraint to my simulator and see how much each scheduler loses.
- Replace my given-rate model with a small MIMO/MMSE rate so the metric costs something.
- Run `benchmark_speed.py --gpu` on a real GPU, then compare my CuPy argmax with cuMAC's
  block-per-PRB-group design and the bitonic-sort variant.
- Build an `LinkAdaptation` stage (OLLA + BLER) under the scheduler, as NVIDIA's framework does.
