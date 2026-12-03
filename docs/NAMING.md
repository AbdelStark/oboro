# Naming, etymology, phonology, and wire identifiers

Oboro (`朧`, romaji `oboro`, kana `おぼろ`) is the project name, Cargo workspace prefix, CLI binary, and wire-format namespace for our zero-knowledge inference prover targeting dense (`Llama 3.1 8B`) and sparse Mixture-of-Experts (`Llama 4 Maverick 17B-128E Instruct`, `400.71B` total / `17.18B` active) language models. For the full protocol architecture, see [SPEC.md](../SPEC.md) and [01-statement-and-threat-model.md](spec/01-statement-and-threat-model.md).

## 1. Etymology and cryptographic meaning of Oboro (`朧`)

In classical Japanese literature (*Man'yoshu*, *The Tale of Genji*), `朧` (*oboro*) denotes veiled luminescence, canonically `朧月` (*oborozuki*): the full moon shining through spring night mist so that its presence and position are unmistakable while the interior behind the mist stays unseen.

The character `朧` decomposes into two components:

- Left semantic radical `月` (*tsuki*, moon / circle), encoding the Mersenne-31 stereographic Circle group ($p = 2^{31} - 1 \equiv 3 \pmod 4$, $|C(\mathbb{F}_p)| = 2^{31}$) and coefficient-form Circle-Ligerito polynomial commitments (`12-M31 = QM31[w]/(w^3 - u)`, `K2xT3` `45`-multiply tower, unconditional `Policy 3 D/3` unique decoding radius with $\varepsilon_{\text{PCS}} \le 2^{-360}$).
- Right phonetic-mythic component `龍` (*ryu*, dragon), marking `400.71B`-parameter frontier MoE scale.

Three technical properties of the prover map directly onto this name:

1. Veiled zero-knowledge (`TV = 0`) with uncompromised `2^-128` post-quantum soundness (`0` spot-checking). Where `FlashProve v0.16.0` lacks a batch zero-knowledge proof and `FlashProve-Next` (`arXiv:2611.33741`) drops soundness to cost-weighted spot-checking (`NI-315` $\varepsilon \le 2^{-40}$, `ExtSeed-153` $\varepsilon \le 2^{-20}$) or exposes public weight tiles (`Relation 6`), Oboro keeps persistent model weights (`M_0^{reg}`), prompts, multi-turn `DLSM-KV` prefix-tries, and per-token expert routing (`1` of `128` routed experts per odd Maverick layer) behind a `TV = 0` statistical veil (`Stele-U(X) + PSC(Y)` `MaskLedger` with `0` re-materialized virtual columns) while proving `100%` of tokens and layers at `>= 128-bit` PQ-QROM soundness (`GR-4` World B, $Q_{\text{RO}} = 2^{100}$, `k = 0` Zero-PoW).
2. Single-stroke phantom cut (`朧斬り`, *oboro-giri*). In Japanese swordsmanship, *oboro-giri* is a single unseen stroke. Oboro collapses `FlashProve v0.16.0`'s $\lceil B/6 \rceil + 2$ full-model scans (`3..13` passes over `400.71B` weights) down to the irreducible `1.000x` single-pass causal floor in `Regime M-Cached` (`0.015625x` passes per request at $B = 64$ in `Regime B-Sync`, `0 B` GPU HBM for cached weight codewords) and restricts matmul sumchecks on Llama 4 Maverick to the `17.18B` active parameters (`23.32x` sparse reduction over `400.71B`).
3. Cryptographic naming lineage. *Penumbra* names a veiled lunar halo in Latin; `Oboro` is its 5-letter Japanese counterpart (`o-b-o-r-o`) alongside `Noir`, `Stwo`, `Binius`, and `Jolt`.

## 2. Six-language phonological and keyboard audit

Candidate screening enforced strict cross-linguistic phonotactic filters across Japanese, English, French, Spanish, Arabic, and Mandarin: no consonant clusters, no affricates or palatals (`tsu`, `ryu`, `sh`, `ch`, `dz`), no vowel diphthongs (`ai`, `ei`, `ou`, `ui`), no silent word-initial `h` (French/Spanish), no silent word-final `-e` (English/French), no word-final `-ku` (French `/ky/` homophone collision), no intervocalic `s` (French `/z/` voicing), no soft `gi`/`ge` (`/dʒ/` or `/ʒ/`), and no `/p/` or `/v/` phonemes (absent in Modern Standard Arabic).

| Language | IPA transcription | Spoken guide | Phonotactic and orthographic properties |
| :--- | :--- | :--- | :--- |
| Japanese | `/o.bo.ɾo/` | `おぼろ` (*o-bo-ro*, pitch `0` / `2`) | Native 3-mora *yamato-kotoba* word (`朧`); zero macrons (`o`/`u` long-vowel ambiguity) in ASCII romaji. |
| English | `/oʊˈbɔːroʊ/` or `/əˈbɒroʊ/` | `"oh-BO-roh"` | Three pure `o` vowels prevent silent-`-e` truncation or diphthong misreading on first sight. |
| French | `/ɔ.bɔ.ʁo/` | `"o-bo-ro"` | Zero silent `h`, zero silent `-e`, zero `-ku` trap, zero intervocalic `s` voicing, zero `gi`/`ge` softening. |
| Spanish | `/oˈβo.ɾo/` | `"o-bo-ro"` | Native open `V.CV.CV` syllable cadence and single alveolar tap `/ɾ/` with natural penultimate stress on `bo`. |
| Arabic | `/ʔoː.boː.roː/` | `أوبورو` (*'oboro*) | Uses native `ب` (`/b/`, avoiding missing `/p/`) and `ر` (`/r/`), pronounceable across Maghrebi, Levantine, Egyptian, and Gulf dialects. |
| Mandarin | `/o˥.pwo˧˥.luo˧˥/` | `"o-bo-luo"` (`欧博罗`) | Rounded vowel harmony (`o-o-o`) with one intervocalic liquid, avoiding consecutive `r/l` syllable collisions. |

On both ANSI/ISO QWERTY and French AZERTY keyboards, typing `o-b-o-r-o` (`5` characters) alternates hands on every keystroke (`Right -> Left -> Right -> Left -> Right`) and forms a symmetric visual glyph (`o_o_o`).

## 3. Workspace crates, CLI binaries, and 16-byte wire headers

### 3.1 Nine-crate Rust workspace

```text
oboro/                        # Repository root (GitHub: AbdelStark/oboro)
├── crates/
│   ├── oboro                 # Public SDK facade and negative-control test suite
│   ├── oboro-core            # M31 / CM31 / QM31 / 12-M31 (K2xT3) / 16-M31 fields, SHA-512 Transcript512, wire headers
│   ├── oboro-pcs             # Circle-Ligerito Policy 3 D/3 UDR, odd-tail validator, Q44 d_cap*=11 dedup, MaskLedger
│   ├── oboro-ir              # Llama 3.1 8B & Maverick 400B blueprints, JoinedTailPlan, Exact-CQIS & Native-FP profiles
│   ├── oboro-moe             # Bijective top-1 router tie-break, Shout/LogUp* crossovers, iRoPE/NoPE, DLSM-KV bounds
│   ├── oboro-cuda            # sm_90/sm_100 INT8 split-accumulator Tensor Core GEMV & acc96 lazy-M31 kernels/roofline
│   ├── oboro-prover          # Single-pass 1.000x M-Cached / B-Sync / B-Async prover engine
│   ├── oboro-verifier        # Standalone <10 ms verifier (`0` model weight reads)
│   └── oboro-cli             # CLI binaries: `oboro`, `oboro-prove`, `oboro-verify`
```

### 3.2 CLI surface

Executable `v0.1.0` workspace commands implemented in `crates/oboro-cli`:

```sh
# Inspect blueprints, run end-to-end OBRM + OBRO demo, and print FlashProve comparison
oboro models
oboro demo
oboro compare-flashprove

# Write certified .obm + single-pass .obp proof and verify with zero private weight access
oboro prove  --weights model.obm --out proof.obp
oboro verify --public-fixture --weights model.obm --proof proof.obp

# Standalone proving and strict World B PQ-QROM verification binaries
oboro-prove  --weights model.obm --out proof.obp
oboro-verify --public-fixture --weights model.obm --proof proof.obp --strict-qrom-128
```

Target `v1.0` full-checkpoint CLI surface:

```sh
# Certify persistent 400.71B MoE or 8.03B dense weights once offline (M-Cached L0 codeword)
oboro commit-model --model meta-llama/Llama-4-Maverick-17B-128E-Instruct --out maverick.obm

# Full-checkpoint single-request and lockstep B-Sync batch proving/verification
oboro prove  --weights maverick.obm --io session.json --profile exact-cqis --out proof.obp
oboro verify --model-id maverick.v1 --io public-io.json --proof proof.obp

oboro-prove  --batch-sync 64 --weights llama31-8b.obm --requests batch.jsonl --out batch.obp
oboro-verify --weights llama31-8b.obm --proof batch.obp --strict-qrom-128
```

### 3.3 Binary magic headers (`OBRO` `.obp` and `OBRM` `.obm`)

Both artifacts begin with a fixed 16-byte header. Compact proof transcripts bind the first eight bytes and normalize the length to zero before deriving challenges. The decoder enforces the exact transmitted length. Non-zero reserved bits or unknown version/profile tags trigger immediate deterministic parser rejection.

| Byte offset | `.obp` proof header (`ObroHeader`) | `.obm` certified model header (`ObrmHeader`) |
| :--- | :--- | :--- |
| `0..4` | `[0x4F, 0x42, 0x52, 0x4F]` (ASCII `"OBRO"`) | `[0x4F, 0x42, 0x52, 0x4D]` (ASCII `"OBRM"`) |
| `4` | `0x01` (`PROTOCOL_VERSION_V1`) | `0x01` (`PROTOCOL_VERSION_V1`) |
| `5` | `ArithmeticProfile`: `0x01` `ExactCqis12M31WorldB`, `0x02` `ExactCqis16M31Td`, `0x03` `NativeFp8Ziv`, `0x04` `NativeBf16Ziv`, `0x05` `NativeMxfp4Ziv` | `ArithmeticProfile`: `0x01` `ExactCqis12M31WorldB`, `0x02` `ExactCqis16M31Td`, `0x03` `NativeFp8Ziv`, `0x04` `NativeBf16Ziv`, `0x05` `NativeMxfp4Ziv` |
| `6` | `RegimeFlags`: `bit 0` `M_CACHED` (`1 = M-Cached`, `0 = M-Stream`); `bit 1` `B_SYNC` (`1 = B-Sync`, `0 = single / B-Async`); `bit 2` `ACTIVE_MOE` (`1 = contraction-first MoE`); `bit 3` `ZK_TV0` (`1` mandatory in ZK mode); `bits 4..7 = 0` | `RegimeFlags`: `bit 0` `M_CACHED`; `bit 1` `B_SYNC`; `bit 2` `ACTIVE_MOE`; `bit 3` `ZK_TV0`; `bits 4..7 = 0` |
| `7` | `0x00` (reserved; non-zero rejected) | `0x00` (reserved; non-zero rejected) |
| `8..16` | `u64` little-endian payload byte length (`payload_len`) | `u64` little-endian manifest/payload byte length (`payload_len`) |

## 4. Zero-collision audit matrix (`2026-12-03`)

Every finalist was checked on `2026-12-03` across eight registries and ecosystems:

1. Local `/Users/abdel/dev/` workspace (`34` directories, including `sekisho`, `stele`, `tessera`, `hallmark`, `aivo`, `flashprove-wasm-verifier`, `fv-flashprove-bend-verifier`).
2. `AbdelStark/*` on GitHub (`697` repositories enumerated via `gh repo list` plus direct `repos/AbdelStark/<name>` `HTTP 404` check).
3. `Lucid-Computing/*` on GitHub (`111` repositories enumerated plus direct `HTTP 404` check).
4. Starknet, Dojo, and Observatory organizations (`keep-starknet-strange/*` [`147` repos], `dojoengine/*` [`60` repos], `starkware-libs/*`, `cartridge-gg/*`, `ai-verification-observatory/*`).
5. `crates.io` registry API (`https://crates.io/api/v1/crates/<name>` verified `HTTP 404 Not Found` across `6/6` core and CLI crate names: `<name>` plus `<name>-{core,pcs,prover,verifier,cli}`).
6. macOS Homebrew (`formulae.brew.sh/api/{formula,cask}/<name>.json` verified `HTTP 404 Not Found`).
7. Global ZK and cryptography GitHub repositories (`gh search repos "<name> zk OR prover OR stark OR snark"` against `halo2`, `plonky3`, `stwo`, `binius`, `jolt`, `sp1`, `risc0`, `zo0k`, `flashprove`, `korrekt`, `shinigami`, `satori`).
8. IACR ePrint archive and academic cryptography literature (zero protocol, scheme, or author surname collisions).

| Rank & name | Kanji | Syllables | `/Users/abdel/dev/` | `AbdelStark/*` & `Lucid-Computing/*` | Starknet / Dojo (`5` orgs) | `crates.io` (`6/6` core & CLI crates) | Homebrew formula & cask | Global ZK / IACR hits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#1` `oboro` (selected) | `朧` | `o·bo·ro` (`5` chars) | `CLEAR` | `404 CLEAR` | `404 CLEAR` | `6/6 404 CLEAR` | `404 CLEAR` | `0` ZK hits (`<= 23` stars non-crypto) |
| `#2` `kirari` (backup 1) | `煌` | `ki·ra·ri` (`6` chars) | `CLEAR` | `404 CLEAR` | `404 CLEAR` | `6/6 404 CLEAR` | `404 CLEAR` | `0` ZK hits (`<= 86` stars non-crypto) |
| `#3` `kanawa` (backup 2) | `金輪` | `ka·na·wa` (`6` chars) | `CLEAR` | `404 CLEAR` | `404 CLEAR` | `6/6 404 CLEAR` | `404 CLEAR` | `0` ZK hits (`<= 4` stars globally) |
| `#4` `atemi` (backup 3) | `当身` | `a·te·mi` (`5` chars) | `CLEAR` | `404 CLEAR` | `404 CLEAR` | `6/6 404 CLEAR` | `404 CLEAR` | `0` ZK hits (`<= 1` star globally) |
| `#5` `kiwami` (backup 4) | `極み` | `ki·wa·mi` (`6` chars) | `CLEAR` | `404 CLEAR` | `404 CLEAR` | `6/6 404 CLEAR` | `404 CLEAR` | `0` ZK hits (`<= 2` stars non-ZK) |

## 5. Verified backup names (`#2` through `#5`)

Four collision-free backups remain reserved for future sub-protocols, companion tools, or hardware appliances:

- `Kirari` (`煌` / `きらり`, IPA `/ki.ɾa.ɾi/`, CLI `kirari`, `.krp`, magic `KRRI` `0x4B525249`): mimetic Japanese term for the single glint of light off a drawn blade (*katana ga kirari to hikaru*), contrasting a single `1.000x` weight pass (`kir-`, echoing `切り`) against `FlashProve`'s multi-pass strobe (`3..13` scans). Ranked `#2` behind `oboro` solely because consecutive liquid syllables `ra-ri` require extra care in Mandarin (`"ki-la-li"`).
- `Kanawa` (`金輪`, IPA `/ka.na.wa/`, CLI `kanawa`, `.knw`, magic `KNWA` `0x4B4E5741`): literally "metal/golden circle", uniting Circle-Ligerito (`輪`), the Buddhist/Japanese idiom `金輪際` (*konrinzai*, unbreakable bound), and `金輪継ぎ` (*kanawa-tsugi*), temple carpentry's interlocking T-key splice locked by a single pin with zero glue or nails (mirroring transparent `0`-setup `JoinedTailPlan` splicing). Contains zero `r/l` liquids across all six languages.
- `Atemi` (`当身`, IPA `/a.te.mi/`, CLI `atemi`, `.atp`, magic `ATMI` `0x41544D49`): classical *jujutsu* / *kenjutsu* strike aimed exclusively at exposed vital points (*kyusho*) rather than an opponent's full mass, mirroring contraction-first active-expert MoE proving (`17.18B` active out of `400.71B` total parameters). Uses only `/t/` and `/m/` consonants (`0` liquids).
- `Kiwami` (`極み`, IPA `/ki.wa.mi/`, CLI `kiwami`, `.kwp`, magic `KWMI` `0x4B574D49`): nominalized form of `極める` (*kiwameru*, the theoretical extremum), marking the `1.000x` causal weight lower bound, `TV = 0` zero-materialization ZK, and `k = 0` Zero-PoW QROM security.

## 6. Disqualified near-misses (do not re-propose)

The following candidates failed empirical collision or cross-linguistic checks and are permanently excluded:

| Disqualified candidate | Disqualification reason |
| :--- | :--- |
| `sekisho`, `akashi` | Already used in `Lucid-Computing/sekisho` and `Lucid-Computing/akashi` (plus `sh` cluster). |
| `shinrai`, `shinigami`, `raijin`, `hokuto`, `kaku`, `eki`, `kosen`, `mugon`, `oni`, `keza`, `akita`, `kimchi` | Already used in `AbdelStark/*` (`697`-repo audit). |
| `kage`, `nori`, `satoru`, `tsubasa`, `asuka`, `daimyo`, `katana`, `torii`, `sozo`, `saya` | Already used in Starknet / Dojo (`keep-starknet-strange/*`, `dojoengine/*`). |
| `rito`, `akira` | Brand/phonetic overlap with Starknet ecosystem (`Raito` Bitcoin STARK client, `AbdelStark/raito-jepa`, `LayerAkira`). |
| `towa` | Collides in ZK literature with cryptographer Patrick Towa (co-author of *Zeromorph* and *Stackproofs*). |
| `kasumi` | Collides in cryptography with the 3GPP `KASUMI` block cipher. |
| `kiri` | Taken on `crates.io` (`5,102` downloads) and collides in France with Bel Group's *Kiri* cheese brand. |
| `kira`, `kodama`, `takumi`, `koba`, `kagura`, `nakago`, `akari`, `tobari`, `kagami`, `kagari`, `miwa`, `kiwa` | Taken on `crates.io` (`kira` `1.26M` dl; `kodama` `763k` dl; `takumi` `245k` dl; `tobari` + Circom ZKP toolkit; `kiwa` + ZK range-proof repo). |
| `makoto` | Collides with `makoto-project/makoto` (SLSA cryptographic provenance) and `Clear-Sights/Makoto`. |
| `kido` | macOS CLI binary collision (`kido-sh/kido`, `516` stars). |
| `koku`, `saku`, `haku` | French homophone collision (`-ku` pronounced `/ky/` = *cocu* / *cul*). |
| `sumi` | French homophone collision (`/sy.mi/` = *soumis*, "submissive"). |
