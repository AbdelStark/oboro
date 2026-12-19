import SessionScan
import AdaptiveVerification

/-! Fix the BF16 files before choosing the oracle. An accepted registry
can depend on earlier oracle replies, but cannot select new weight data. -/
namespace FixedModel
open TileMap (locate)
open WeightRows (Manifest pair address)
open FrozenDecoder (Source table blank)
open JointPrefix (zeros)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open QueryStream (Hash replay)
open JointInputs (History)
open SessionInputs (Files Pins Entries)
open SessionScan (Reports ledger)
open EmbeddingPaths (Pin Row Registered)
open OracleAddress HashDependencies
open TileInputs (Tile model)
open WireOctets (view)
open ArchiveTape (Session)
open ArchiveSession (Trace)
open LayerSchedule (program Result)
open Cslib Cslib.Quantum Cslib.Crypto.QROM
open scoped BigOperators
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

/-- The fallback is unreachable under a manifest. Neither the registry
image nor a digest or randomizer is an input to the source. -/
def raw (files : WeightRows.Files) (i : Fin 336) : Source :=
  let t := locate i
  let gd := (GridScan.scan (files t.role)).getD (0,0)
  { low := TileMap.low t, high := TileMap.high t
    width := TileMap.width t.role, k := TileMap.k t.role
    rows := TileMap.rows t, digits := gd.2
    w := fun u l a =>
      let j := ((ProductReplay.blocks (zeros (TileMap.low t)) (zeros (TileMap.high t)))
        (u,l)).val
      if j < TileMap.rows t then
        pair gd.1 (if a.val < TileMap.k t.role then
          (files t.role)[address t j a.val]?.getD 0 else 0)
      else blank }

variable {files : WeightRows.Files} {db : History}

theorem source {x : ModelImage.Image} (m : Manifest db x files) :
    raw files = WeightBasis.sources x files := by
  funext i
  simp only [raw, m.scan, Option.getD_some]
  rfl

/-- Concrete conclusions at every one of the received openings, and
the simultaneous model statement for all five request histories. -/
def Faithful {src : Fin 336 → Source} (s : Session src db) : Prop :=
  (∀ i, let t := table (src i) (s.panels i)
        ¬ DecodedProjection.FalseInteger t ∧
        ∀ edge u, CausalEvaluation.Enclosed t edge u → edge.exact = some u) ∧
  ∀ (rot : RotaryWords.Table) (ranges : List UnaryRuns.Range)
    (w : ℕ → Row) (reg : Registered db (ModelImage.embeddingRoot s.x) w)
    (traces : ∀ b, Trace s (program s (RmsRow.operators rot ranges) w reg) b),
    Result s (RmsRow.operators rot ranges) w reg traces

theorem faithful {src : Fin 336 → Source}
    (good : PublicReceiver.Correct src db) (s : Session src db) : Faithful s := by
  refine ⟨fun i => ⟨?_,?_⟩,good.2 s⟩
  · exact fun bad => good.1 (.inr (.inr ⟨i,_,_,⟨s.release i⟩,.inl bad⟩))
  · intro edge u enclosed
    by_contra bad
    exact good.1 (.inr (.inr ⟨i,_,_,⟨s.release i⟩,.inr ⟨edge,u,enclosed,bad⟩⟩))

def Correct (files : WeightRows.Files) (db : History) : Prop :=
  ∃ (fn : Functional db) (clean : ¬ AuthenticatedGraph.Alias db),
  ∀ (a : Files) (p : Pins) (h : a.registry.size = 569653) (inv : Digest)
    (reg : ModelImage.Enrolled db inv (digest p.registry) (model a h))
    (file : Manifest db (model a h) files) (hash : Hash) (ts : Fin 336 → Tile)
    (entries : Entries) (ids : Fin 5 → List ℕ) (rs : Reports a p files h db ts hash),
    SessionScan.run hash h reg file fn clean ts = some (entries,ids,rs) →
    let x := model a h
    let src := WeightBasis.sources x files
    Pin db (digest p.catalog) (CatalogWire.encode x (digest p.registry)
      (CatalogWire.norms (CatalogRows.compute src))) →
    replay hash (ledger rs) = true ∧ log (ledger rs) ⊆ db ∧
    (ledger rs).length ≤ PublicReceiver.perSession ∧
    ∃ s : Session src db, s.x = x ∧ s.files = files ∧ s.m = digest p.registry ∧
      s.pin = digest p.catalog ∧ s.bytes = view a.catalog ∧ s.data = entries ∧
      s.req = digest ∘ p.requests ∧ s.tokens = ids ∧
      s.raw = (fun i => view (ts i).body) ∧ s.panels = (fun i => (rs i).panels) ∧
      Faithful s

theorem lift (good : PublicReceiver.Correct (raw files) db) : Correct files db := by
  have fn : Functional db := Classical.byContradiction fun bad => good.1 (.inr (.inl bad))
  have clean : ¬ AuthenticatedGraph.Alias db := fun bad => good.1 (.inl bad)
  refine ⟨fn,clean,?_⟩
  intro a p h inv reg file hash ts entries ids rs ok x src pin
  obtain ⟨_,answers,sub,cap,s,img,m,pinned,bytes,data,req,tokens,wire,panels⟩ :=
    SessionScan.received ok pin
  have manifest := s.manifest
  rw [img] at manifest
  have same := WeightRows.same clean reg reg manifest file
  rw [source file] at good
  exact ⟨answers,sub,cap,s,img,same,m,pinned,bytes,data,req,tokens,wire,panels,faithful good s⟩

def Failed (files : WeightRows.Files) (u : History) : Prop :=
  ∃ db, db ⊆ u ∧ ¬ Correct files db

theorem included {u : History} (bad : Failed files u) :
    AdaptiveVerification.Failed (raw files) u := by
  obtain ⟨t,sub,fail⟩ := bad
  exact ⟨t,sub,fun ok => fail (lift ok)⟩

variable {W : Type} [Fintype W]

open Classical in
/-- The files are fixed outside the expectation. Enrollment images, pins,
requests and all openings are quantified inside the failure event. -/
theorem bound (files : WeightRows.Files) (w0 : W) (take : Interleaved.Plan Address Digest W Calls)
    (g : Interleaved.Work Address Digest W Calls) :
    (𝔼 h : Address → Digest, Interleaved.probability initial w0 take g h
      (Failed files)) < 1 / 2^179 := by
  refine lt_of_le_of_lt ?_ (AdaptiveVerification.bound (raw files) w0 take g)
  apply Finset.expect_le_expect
  intro h _
  unfold Interleaved.probability
  apply Finset.sum_le_sum
  intro a _
  split
  next bad => rw [ite_eq_left (included bad)]
  next => split <;> first | exact sq_nonneg _ | exact le_rfl

end
end FixedModel
