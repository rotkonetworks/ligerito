# Security Model, Fiat-Shamir Transcript, and ROM Assumptions

This document specifies the cryptographic assumptions, complete Fiat-Shamir transcript schedule, concrete security loss, and claimed security properties of the `ligerito` polynomial commitment scheme (PCS), `ligerito-bitz` hybrid integer-R1CS SNARK, and `ligerito-vm` (`bitz_vm`) RV32IM proof system.

It serves as the normative reference for formal verification (issue `#4`) and hardening work (`#2`, `#5`, `#6`, `#7`–`#13`).

---

## 1. Scope and Current Boundaries

| Layer | Crate / Module | What is proved today | Explicitly NOT provided today |
|---|---|---|---|
| Base PCS / IOPP | `ligerito` (`prover.rs`, `verifier.rs`, `security.rs`) | Evaluation / linear-claim soundness of Reed-Solomon encoded binary-field polynomials over $\mathbb{F}_{2^{128}}$ | Zero-knowledge in `bitz_vm` (`#2`, though `ligerito::zk` provides HVZK blinding for standalone PCS) |
| Hybrid Integer PCS & R1CS | `ligerito-bitz` (`pcs.rs`, `gkr.rs`, `ring_switch.rs`, `snark.rs`) | Commit-before-$q$ dual-prime integer R1CS zerocheck + GKR grand-product + ring-switch opening | Zero-knowledge blinding (`#2`), recursion / verifier circuit (`#5`) |
| RV32IM zkVM | `ligerito-vm` (`bitz_vm.rs`) | Public-validity execution of RV32IM programs with gas metering and offline memory checking | Private advice inputs (`#11`), zero-knowledge (`#2`), provable non-OOG faults (`#8`), succinct memory root (`#10`), concurrent privacy (`#6`) |

---

## 2. Random Oracle Model (ROM) Assumption

All non-interactive proofs in `ligerito`, `ligerito-bitz`, and `ligerito-vm` are compiled from public-coin Interactive Oracle Proofs (IOPs) via the **BCS / Fiat-Shamir transform** (Ben-Sasson, Chiesa, Spooner).

### 2.1 Idealized Oracle

We model the underlying hash functions as a **programmable random oracle** $\mathcal{O} : \{0,1\}^* \to \{0,1\}^{256}$ (and XOF expansion as independent uniform 256-bit blocks indexed by a monotonic counter):

- **Merkle commitments (`ligerito-merkle`)**: BLAKE3 with 256-bit digests, modeled as a collision-resistant random oracle with collision bound $\epsilon_{\text{Merkle}}(Q_{\text{RO}}) \le \frac{3 Q_{\text{RO}}^2}{2^{257}}$ for an adversary making $Q_{\text{RO}}$ oracle queries.
- **Core `ligerito` default transcript (`Blake3Transcript`)**: Bare-metal BLAKE3 sponge (`ligerito/src/transcript.rs`), initialized with domain label `b"ligerito-v1"`, absorbing `(len(label) || label || len(data) || data)` and ratcheting with a monotonic `squeeze_counter` under `B3_FLAG_DERIVE_KEY_MATERIAL` before each counter-mode XOF squeeze.
- **`ligerito-bitz` / `bitz_vm` primary transcript (`Sha256Transcript`)**: `FiatShamir::new_sha256(0)` (`ligerito-bitz/src/pcs.rs:340, 626`), absorbing `label || u64_le(len(data)) || data` into a running SHA-256 state and squeezing via counter-incremented cloned SHA-256 digests.
- **Integer R1CS prime-field transcript (`PrimeFs`)**: Iterative SHA-256 state chain (`ligerito-bitz/src/snark.rs:81-106`), seeded from `cm_1`'s 32-byte Merkle root and re-absorbed into the primary transcript via `b"bitz-r1cs-dual-fs"`.
- **Dual-prime sampling (`derive_dual_primes`, `sample_prime_below`)**: Domain-separated SHA-256 (`ligerito-bitz/src/snark.rs:228-262`, `prime.rs:175-199`).

### 2.2 Black-Box vs. Non-Black-Box Boundary

Today, all proofs are **flat** (no verifier circuit arithmetizing the hash). Therefore, the ROM is used strictly in a **black-box** manner. Any future recursion or proof aggregation (`#5`) that arithmetizes a hash inside a circuit enters the **non-black-box** regime and requires a separate heuristic-instantiation analysis for a circuit-friendly hash.

---

## 3. Complete Transcript Schedule and Domain Separation

Every absorb and squeeze operation is listed in exact execution order. Prover and verifier execute identical transcript sequences; any divergence causes challenge mismatch and rejection.

### 3.1 Layer A — Core `ligerito` PCS (`prover.rs` / `verifier.rs`)

Executed inside `prove_grinded_with_post_commit_linear_claims` / `verify_grinded_with_post_commit_linear_claims` (and standard `prove` / `verify`):

| Step | Op | Domain Label / Method | Payload / Output | Source |
|---|---|---|---|---|
| A1 | Absorb | `b"ligerito-v1-config"` | `[initial_dim, initial_k, recursive_steps, num_queries, log_dims..., ks...]` as `u32_le` | `data_structures.rs:239-253` |
| A2 | Absorb (cond.) | `b"ligerito-v1-rate"` | `u32_le(log_inv_rate)` — absorbed iff `log_inv_rate != LOG_INV_RATE` (`2`) | `data_structures.rs:254-256` |
| A3 | Absorb | `absorb_root` (`b"merkle_root"`) | Initial commitment root `cm_0.root` (32 bytes) | `prover.rs`, `verifier.rs` |
| A4 | Callback | *(Caller post-commit closure)* | Layers B and C execute here, strictly after `cm_0.root` is bound | `prover.rs`, `verifier.rs` |
| A5 | Absorb | `b"ligerito-v1-linear-claims"` / `b"ligerito-v1-linear-claim-len"` + `absorb_elem` (or `b"ligerito-v1-claims"` / `b"ligerito-v1-claim-index"`) | `claims.len()`; for each claim: `weights.len()` and `value` (or `index` and `value`) | `eval_proof.rs:45-60, 88-97` |
| A6 | Squeeze | `get_challenge::<GF(2^128)>` | `initial_k` tensor challenges $\rho_0$; then `claims.len()` batching challenges $\alpha_k$ (if non-empty) | `prover.rs`, `verifier.rs` |
| A7 | Loop | `absorb_elem` × 3 → `get_challenge` | Evaluation sumcheck rounds (`s0, s1, s2` → challenge $r_j$) | `prover.rs`, `verifier.rs` |
| A8 | Absorb | `absorb_root` (`b"merkle_root"`) | First folded commitment `cm_1.root` | `prover.rs`, `verifier.rs` |
| A9 | Grind (if `grind_bits > 0`) | `b"ligerito-query-grind-v1"` (`QUERY_GRIND_DOMAIN`) | Absorb `u64_le(nonce)`, squeeze `GF(2^128)`, require `grind_bits` trailing zero bits | `transcript.rs:45-55, 862` |
| A10 | Squeeze | `get_distinct_queries`, `get_challenge` | `num_queries` sorted distinct row indices in `[0, n_0)`; row-batching challenge $\alpha$ | `prover.rs`, `verifier.rs` |
| A11 | Absorb / Squeeze | `absorb_elem(s_0)` → `get_challenge` (if gluing eval residual) | Induced sumcheck target `s_0`; glue challenge $\beta$ | `prover.rs`, `verifier.rs` |
| A12 | Recursive loop `i = 0..recursive_steps` | Sumcheck: `absorb_elem` × 3 → `get_challenge`; then either: final `absorb_elems(&yr)` + Grind (A9) + `get_distinct_queries`; or next `absorb_root(cm_next)` + Grind (A9) + `get_distinct_queries` + `alpha` + `absorb_elem(s)` + `beta` | Recursive Ligero folding and sumcheck rounds | `prover.rs`, `verifier.rs` |

### 3.2 Layer B — `ligerito-bitz` (`pcs.rs`, `gkr.rs`, `snark.rs`)

Executed around and inside `BitzPcs::prove_post_commit_hybrid_claims_with_rate` / `verify_post_commit_hybrid_claims_with_rate`:

| Step | Op | Domain Label | Payload / Output | Source |
|---|---|---|---|---|
| B0 | Init | `FiatShamir::new_sha256(0)` | SHA-256 transcript with domain separation enabled | `pcs.rs:340, 626` |
| B1 | Absorb | `b"ligerito-bitz-post-commit-v2"` | Caller `context` bytes (for `bitz_vm`, the 32-byte `bitz_context` digest) | `pcs.rs:341, 627` |
| B2 | Absorb | `b"bitz-shape"` | 13 bytes: `[bits_per_elem: u8, r1: u8, r2: u8, log_poly: u8, log_inv_rate: u8, rows_f: u64_le]` | `pcs.rs:342-351, 628-637` |
| B3 | Layer A1–A3 | *(Core `ligerito` config + `cm_0.root`)* | Absorbs `VerifierConfig` (including rate) and `cm_1`'s Merkle root `root1` | `pcs.rs:354, 639` |
| B4 | Absorb | `b"bitz-root"` | `root1` (32 bytes) explicitly re-absorbed before caller `make_claims` closure | `pcs.rs:360, 645` |
| B5 | Caller `make_claims` | *(See Layer C for `bitz_vm`, or `IntegerR1cs` below)* | Produces post-commit `PostCommitClaim`s and extra `LinearClaim`s | `pcs.rs:362, 647` |
| B6 | Loop per `PostCommitClaim` | `b"bitz-claim-params"` | `q: u64_le`, `mu % q: u64_le`, `v1[i] % q`, `v2[j] % q` | `pcs.rs:279-290, 388, 673` |
| B7 | Absorb | `b"bitz-col-mu"` | `col_mu[0..l2]` as `u128_le` | `pcs.rs:462, 697` |
| B8 | GKR grand product | `b"bitz-gkr-round"`, `b"bitz-gkr-layer-evals"`, `b"bitz-gkr-col-claims"` | Round polys `[t0, t_inf]`, layer evals `[v0, v1]`, final column claims; challenges via `get_challenge::<GF(2^128)>` | `gkr.rs:561-1146` |
| B9 | Squeeze & Absorb | `get_challenge` × 2 → `b"bitz-rs-val"` | Ring-switch challenges `alpha`, `gamma`; absorb `lin.value` | `pcs.rs:478-482, 704-706` |
| B10 | Layer A5–A12 | *(Core `ligerito` linear-claim opening)* | Closes all ring-switch + extra linear claims in one `GrindedLigeritoProof` | `pcs.rs:354, 639` |

#### Dual-Prime Integer R1CS Sub-Transcript (`snark.rs`)

Executed inside `make_claims` (step B5):

| Step | Op | Domain Label | Payload / Output | Source |
|---|---|---|---|---|
| R1 | Absorb (primary) | `b"bitz-r1cs-instance"` | 32-byte `inst_digest` | `snark.rs:615, 685`; `bitz_vm.rs:3438` |
| R2 | Seed `PrimeFs` | `PrimeFs::from_seed(*root1)` | 32-byte `root1`; then `pfs.absorb(b"ctx", &ctx)`, `pfs.absorb(b"instance", &inst_digest)` | `snark.rs:616-618`; `bitz_vm.rs:3439-3441` |
| R3 | Sample primes | `b"ligerito-bitz-dual-prime-q1-v3"`, `b"ligerito-bitz-dual-prime-q2-v3"`, `b"ligerito-bitz-dual-prime-retry"`, `b"ligerito-bitz-prime-v1"` | Distinct primes $q_1, q_2 \in [2^{61}, \min(2^{62}, \lfloor(2^{128}-1)/\ell_1\rfloor)]$ | `snark.rs:228-262`, `prime.rs:175-199` |
| R4 | Zerocheck (`q1`, `q2`) | `b"prime-q"`, `b"sc-round"`, `b"a-val"`, `b"b-val"`, `b"c-val"` | Challenges via `PrimeFs::challenge_u64(q)` (SHA-256 with `b"chal" \|\| state`) | `snark.rs:98-105, 431-573` |
| R5 | Re-bind (primary) | `b"bitz-r1cs-dual-fs"` | Final 32-byte `pfs.state` absorbed back into primary `lig_fs` | `snark.rs:623, 692`; `bitz_vm.rs:3451` |

### 3.3 Layer C — `ligerito-vm` (`bitz_vm.rs`)

Public input digest `bitz_context` (`bitz_vm.rs:3314-3332`):
`SHA-256(b"ligerito-vm-bitz-native-v1" || stmt.transcript_digest() || final_pc || len(rts) || rts || len(romts) || romts || len(ramts) || ramts)` — passed as `context` into step B1.

Inside the `make_claims` callback (step B5), after R1–R5:

| Step | Op | Domain Label | Payload / Output | Source |
|---|---|---|---|---|
| V1 | Bitwise zerocheck | `b"bitz-vm-bw-round"`, `b"bitz-vm-bw-evals"`, `b"bitz-vm-bw-cc"` | GF(2) XOR/AND/OR zerocheck on `cm_1`'s packed bits | `bitz_vm.rs:2399-2536, 3455` |
| V2 | Squeeze | `get_challenge` × 3 | Phase-2 offline memory-checking challenges $\alpha, \beta_c, \gamma \in \mathbb{F}_{2^{128}}$ | `bitz_vm.rs:3459-3461` |
| V3 | Fork `fs2` | `b"bitz-vm-cm2-domain"` | `fs2 = lig_fs.clone()`, absorb `ctx`, run nested `prove_grinded_with_post_commit_linear_claims` for `cm_2` | `bitz_vm.rs:3480-3489` |
| V4 | Inside `cm_2` | `b"bitz-vm-cm2-root"` → `chi`; `b"bitz-vm-gp-round"`, `b"bitz-vm-gp-finals"`; `batch_if`; `b"bitz-vm-if-cc"` → `r_if_lane` | Binds `cm_2` root, factor consistency, running-product step zerocheck, and `cm_1 <-> cm_2` interface column claims | `bitz_vm.rs:3491-3560` |
| V5 | Re-bind into `lig_fs` | `b"bitz-vm-cm2-root-bind"`, `b"bitz-vm-if-cc-bind"` | Absorbs `root2` and `if_col_claims` into `lig_fs`; squeezes `if_rs_alpha`, `if_rs_gamma` for `cm_1` ring-switch | `bitz_vm.rs:3578-3582` |

### 3.4 Domain-Separation Audit Findings (Preconditions for `#4`)

Auditing every call site at commit `e0706d5` identified six concrete items that formal verification (`#4`) must either assume as preconditions or tighten before mechanizing:

1. **`PrimeFs::absorb` lacks length prefixes (`ligerito-bitz/src/snark.rs:90-96`)**: Computes `SHA-256(state || label || data)` without length-prefixing `label` or `data`. In `bitz_vm`, all labels are fixed constants and all payloads (`ctx`, `inst_digest`, `u64_le`) are fixed-length, so no collision is reachable today; however, length-prefixing both `label` and `data` is required before claiming general domain separation for arbitrary `context`.
2. **`PrimeFs::challenge_u64` modulo bias (`ligerito-bitz/src/snark.rs:98-105`)**: Uses `u64_le(d[0..8]) % q` without rejection sampling. For $q \in [2^{61}, 2^{62}]$, the maximum single-element probability is $(\lfloor 2^{64}/q \rfloor + 1) / 2^{64} \le 1.25 / q$ (a $\le 1.25\times$ factor per sumcheck round, or $< 0.35$ bits/round). Switching to 128-bit reduction or rejection sampling eliminates this bias completely.
3. **`grind_bits` is not absorbed in the initial config header**: `VerifierConfig::absorb_into` and `b"bitz-shape"` do not include `grind_bits`. When `grind_bits > 0`, grinding binds `QUERY_GRIND_DOMAIN` + `nonce` before each query squeeze, and `admit(&vcfg, proof.grind_bits, policy)` + `proof.pcs.grind_bits == proof.grind_bits` prevent downgrading below policy. Explicitly absorbing `grind_bits` into `ligerito-v1-config` / `bitz-shape` would prevent cross-parameter malleability if a verifier ever accepts multiple `(queries, grind_bits)` profiles.
4. **`absorb_linear_claims` omits `(idx, weight)` entries (`ligerito/src/eval_proof.rs:45-60`)**: Only `claims.len()`, `weights.len()`, and `value` are absorbed. **Soundness precondition**: every `LinearClaim`'s weight vector MUST be deterministically derived from public inputs and challenges already absorbed into the transcript (satisfied in `BitzPcs` and `bitz_vm`, must be preserved by any future caller).
5. **`Sha256Transcript::absorb_bytes` (`ligerito/src/transcript.rs:660-664`)**: Length-prefixes `data` (`u64_le(data.len())`), not `label`. Safe because all call-site labels are fixed ASCII constants; `Blake3Transcript::absorb_labeled` length-prefixes both `label` and `data`.
6. **`MerlinTranscript::absorb_bytes` (`ligerito/src/transcript.rs:524-527`)**: Ignores `_label` and uses the fixed label `b"bound_data"`. Do not use `MerlinTranscript` for `ligerito-bitz` or `ligerito-vm` without fixing label forwarding.

---

## 4. Concrete Security Loss of the Fiat-Shamir Transform

### 4.1 Interactive Round-by-Round Soundness Terms

For a Ligerito level $t$ with message length $m_t$, Reed-Solomon rate $\rho = 2^{-\text{log\_inv\_rate}}$, block length $n_t = m_t / \rho$, $2^{k_t}$ columns, $Q$ opened rows, and challenge field $|F| = 2^{128}$ (`ligerito/src/security.rs`):

| Component | Per-Round / Per-Level Error | Regime / Source |
|---|---|---|
| Ligero row query (unique decoding) | $\epsilon_{\text{query}}(t) = (1 - \delta/2)^Q$, $\delta = 1 - \rho$ | AHIV17 unique-decoding regime |
| Proximity gap (tensor folding) | $\epsilon_{\text{prox}}(t) = k_t \cdot n_t / |F|$ | BCIKS20 / DP24 UDR (constant to confirm in `#4`) |
| Row batching (powers of $\alpha$) | $\epsilon_{\text{batch}}(t) = (Q - 1) / |F|$ | Schwartz-Zippel, degree $Q - 1$ |
| Degree-2 sumcheck ($k_t$ rounds) | $\epsilon_{\text{sc}}(t) = 2 k_t / |F|$ | Schwartz-Zippel |
| Claim gluing ($\beta$) | $\epsilon_{\text{glue}}(t) = 1 / |F|$ | Linear combination |
| Dual-prime R1CS fingerprinting | $\epsilon_{\text{prime}} \le \frac{\log_2(\text{max residual})}{q_1 q_2} + \frac{3 r_2}{q_1} + \frac{3 r_2}{q_2}$ | Two independent primes $q_1, q_2 \ge 2^{61}$ ($q_1 q_2 \ge 2^{122}$, `VeilLigerito.BitZSoundness.dual_prime_product_gt_122`) |
| GKR grand product + ring-switch | $\epsilon_{\text{gkr}} \le \frac{O(r_1 \cdot (r_1 + r_2))}{|F|}$ | Degree-3/2 sumchecks over $\mathbb{F}_{2^{128}}$ |
| Offline memory checking (`bitz_vm`) | $\epsilon_{\text{mem}} \le \frac{2 M}{|F|}$ | Multiset fingerprint polynomial of degree $M = \text{total read/write ops}$ |

### 4.2 BCS / Fiat-Shamir Security Loss in the ROM

Let $\Pi$ be an $R$-round public-coin IOP with round-by-round (state-restoration) soundness error $\epsilon_{\text{rbr}}(i)$ in round $i \in \{1, \dots, R\}$. For any cheating prover $\mathcal{P}^*$ making at most $Q_{\text{RO}}$ queries to the random oracle $\mathcal{O}$ (covering both transcript hashes and Merkle hashes), the non-interactive soundness error in the ROM satisfies:

$$\epsilon_{\text{FS}}(Q_{\text{RO}}) \;\le\; \underbrace{\frac{3 Q_{\text{RO}}^2}{2^{257}}}_{\text{Merkle / RO collisions}} \;+\; Q_{\text{RO}} \cdot \sum_{i \in \mathcal{R}_{\text{alg}}} \epsilon_{\text{rbr}}(i) \;+\; \sum_{t=0}^{L} \frac{Q_{\text{RO}}}{2^{g_{\text{eff}}}} \cdot \epsilon_{\text{query}}(t)$$

where:
- $\mathcal{R}_{\text{alg}}$ indexes all algebraic challenge rounds (dual-prime sampling, R1CS/bitwise/GKR/Ligerito sumchecks, tensor folding, row batching, gluing, offline memory checking);
- $t \in \{0, \dots, L\}$ indexes the $L + 1 = \text{recursive\_steps} + 1$ query phases;
- $g_{\text{eff}}$ is the effective per-phase proof-of-work grinding credit (`grind_bits` under `Release100`, conservatively `grind_bits / 2` under `Release128` in `admit()`, `ligerito/src/security.rs:254-257`).

**Concrete consequence of the $Q_{\text{RO}}$ factor**:
- A single-round union bound $\eta = \sum_i \epsilon_{\text{rbr}}(i)$ gives average-case ROM security $\log_2 Q^*$ where $\eta \cdot Q^* + 3 (Q^*)^2 / 2^{257} = 1$ (computed directly by `SecurityReport::average_case_bits()` in `ligerito/src/security.rs:172-179`).
- Under `AdmissionPolicy::Release128`: every level has $\ge 127$ bits of query soundness (after halved grinding credit), and both the interactive union bound and `average_case_bits()` are enforced to be $\ge 108$ bits over $\mathbb{F}_{2^{128}}$ (limited by the conservative $k \cdot n / 2^{128}$ proximity-gap term at $\log n \in [16, 20]$).
- Under `AdmissionPolicy::Release100`: every level $\ge 99$ bits, union bound $\ge 97$ bits.

---

## 5. Claimed Properties: Knowledge Soundness and Simulation Extractability

### 5.1 Knowledge Soundness (ROM)

**Definition**: There exists an expected-polynomial-time extractor $\mathcal{E}^{\mathcal{O}}$ given black-box access to $\mathcal{P}^*$ and the list of $\mathcal{P}^*$'s random-oracle queries (with ability to rewind and reprogram $\mathcal{O}$) such that whenever $\mathcal{P}^*(x)$ outputs an accepting proof $\pi$ with probability $\varepsilon > \epsilon_{\text{FS}}(Q_{\text{RO}})$, $\mathcal{E}$ outputs a valid witness $w$ with $(x, w) \in \mathcal{R}$ with probability at least $\varepsilon - \epsilon_{\text{FS}}(Q_{\text{RO}})$ (up to polynomial-in-$R$ rewinding loss for the sumcheck rounds, or straight-line extraction for the Merkle-committed codewords via the BCS oracle-query list).

**Current status**:
- **Algebraic & arithmetic invariants** are mechanized in Lean 4 (`lean/VeilLigerito/BitZSoundness.lean`, `LigeritoVmSoundness.lean`, `Soundness.lean`).
- **The ROM extraction reduction** is **not yet mechanized** (tracked in `#4`).

### 5.2 Simulation Extractability (SE)

For public rollups (where proofs are broadcast on-chain and visible to adversaries), plain knowledge soundness is insufficient: an adversary observing a valid proof $\pi$ for statement $x$ must not be able to maul $\pi$ into an accepting proof $\pi' \neq \pi$ for the same or a related statement $x'$ (e.g., re-binding a nullifier, gas limit, or recipient) without knowing a valid witness.

**Definition (Strong Simulation Extractability in the ROM)**: An adversary $\mathcal{A}^{\mathcal{O}, \mathcal{S}}$ is given access to the random oracle $\mathcal{O}$ and a zero-knowledge simulator $\mathcal{S}(x)$ that outputs simulated proofs $\pi_i$ by programming $\mathcal{O}$. There exists an extractor $\mathcal{E}$ such that whenever $\mathcal{A}$ outputs $(x^*, \pi^*)$ with $V^{\mathcal{O}}(x^*, \pi^*) = 1$ and $(x^*, \pi^*) \notin \{(x_i, \pi_i)\}$ (the set of simulated pairs), $\mathcal{E}$ extracts $w^*$ with $(x^*, w^*) \in \mathcal{R}$ except with negligible probability.

**Current status — NOT YET PROVEN**:
1. **Prerequisite `#2` (Zero-Knowledge)**: Simulation extractability requires an HVZK simulator $\mathcal{S}$. `ligerito-bitz` and `bitz_vm` are **not zero-knowledge today**; blinding must be added first (`#2`).
2. **Prerequisite (Canonical Non-Malleable Encoding)**: Strong SE requires that no field of a proof can be altered without invalidating verification or changing a transcript-bound digest. In addition to binding `bitz-shape`, `log_inv_rate`, `context`, `cm_1`/`cm_2` roots, and all prover messages, canonical deserialization and explicit absorption of `grind_bits` (see §3.4.3) are required before proving strong SE in `#4`.

---

## 6. Negative Tests and Reference Interface for Formal Work (`#4`)

### 6.1 Negative Tests (`ligerito-bitz/tests/transcript_binding.rs`)

The following regression tests verify that mutating transcript-bound parameters changes derived challenges and causes verifier rejection:

- `transcript_challenges_diverge_on_single_bit_flip`: single-bit mutations to `context`, `bitz-shape`, or `log_inv_rate` produce distinct `GF(2^128)` challenges.
- `mutated_log_inv_rate_is_rejected`: proving at `log_inv_rate = 1` and verifying under `expected_log_inv_rate = 2` (or mutating `proof.log_inv_rate`) is rejected.
- `mutated_shape_is_rejected`: mutating `bits_per_elem`, `rows_f`, `l2`, or `log_poly` is rejected.
- `mutated_public_context_is_rejected`: mutating the public `context` byte slice is rejected.
- `mutated_claim_params_is_rejected`: mutating `mu`, `v1`, `v2`, or `q` is rejected.
- `mutated_grind_bits_or_nonce_is_rejected`: mutating `grind_bits` or a `grind_nonces` entry is rejected.

### 6.2 Axiom Boundary for `#4` (Lean 4 / EasyCrypt / SSProve)

To mechanize the reduction in `#4` without modeling SHA-256/BLAKE3 internals:
1. Axiomatize a programmable random oracle $\mathcal{O}$ with lazy sampling and query-transcript logging.
2. Prove collision resistance of `ligerito-merkle` ($\le 3 Q_{\text{RO}}^2 / 2^{257}$) in the ROM.
3. Combine the existing Lean 4 algebraic lemmas (`BitZSoundness`, `LigeritoVmSoundness`, `Soundness`) with state-restoration soundness of the IOP to derive the concrete $\epsilon_{\text{FS}}(Q_{\text{RO}})$ bound in §4.2.
4. Once `#2` lands, add the HVZK simulator $\mathcal{S}$ and prove strong simulation extractability in EasyCrypt / SSProve (or Lean) against the same oracle interface.
