import ProjectionOrder
import DecoderSession
import SessionHash

/-! Lift the generated transcripts, model and five decoder
passes to the same fixed-source public receiver event. -/
namespace OrderedReader
open DecoderObserved (Scan)
open DecoderSession (calls Aligned)
open FrozenDecoder (Source)
open ArchiveTape (Session)
open ArchiveSession (Program Trace)
open FieldStream (Block)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open QueryStream (Hash replay)
open JointInputs (History)
open TileInputs (Tile model)
open SessionInputs (Files Pins Entries)
open SessionScan (Reports collect)
open ModelInputs (Data weights)
open EmbeddingStream (row tree)
open EmbeddingPaths (Registered)
open LayerSchedule (program Result)
open SessionHash (Offer Sealed generate Bound)
noncomputable section
set_option maxHeartbeats 1650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {db : History} {hash : Hash} {a : Files} {p : Pins}
    {h : a.registry.size = 569653} {w : Data} {inv : Block} {ts : Fin 336 → Tile}
    {rs : Reports a p (weights w) h db ts hash} {entries : Entries} {ids : Fin 5 → List ℕ}
    {salt : ℕ → Block} {offers : Fin 336 → Offer}

def register (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (w : Data) (inv : Block) (db : History) (salt : ℕ → Block)
    (offers : Fin 336 → Offer) : Option (Sealed a p (weights w) h db hash) := by
  classical
  exact do
    guard (EmbeddingStream.check hash w.embedding salt
      (BarrierChain.block (ModelImage.embeddingRoot (model a h))))
    if log (tree hash w.embedding salt).2 ⊆ db then
      let tiles ← collect (fun i => generate hash a p h (weights w) i (offers i))
      let reports ← ModelInputs.run hash a p h w inv db tiles
      return ⟨tiles,reports⟩
    else none

theorem registered
    (ok : register hash a p h w inv db salt offers = some ⟨ts,entries,ids,rs⟩) :
    EmbeddingStream.check hash w.embedding salt
      (BarrierChain.block (ModelImage.embeddingRoot (model a h))) = true ∧
    log (tree hash w.embedding salt).2 ⊆ db ∧
    (∀ i, Bound hash a p h (weights w) i (offers i) (ts i)) ∧
    ModelInputs.run hash a p h w inv db ts = some (entries,ids,rs) := by
  simp only [register,guard] at ok
  split at ok
  · rename_i registered
    simp only [bind,pure,Option.bind] at ok
    split at ok
    · rename_i seen
      split at ok
      · contradiction
      · rename_i tiles ready
        dsimp only at ok
        split at ok
        · contradiction
        · rename_i reports verified
          cases ok
          exact ⟨registered,seen,fun i => SessionHash.generated
            (SessionScan.collected ready i),verified⟩
    · contradiction
  · contradiction

def scan {src : Fin 336 → Source} {s : Session src db} {R H : Type} {n : ℕ}
    (pg : Program s n R H) (hash : Hash) (members : Fin 5 → List ByteArray) :=
  collect (fun b => ProjectionOrder.scan pg hash b (members b))

theorem served (good : FixedModel.Correct (weights w) db)
    (ok : register hash a p h w inv db salt offers = some ⟨ts,entries,ids,rs⟩) :
    let y := model a h
    let src := WeightBasis.sources y (weights w)
    let u := row w.embedding
    let tape := EmbeddingInputs.ledger (w := w) salt inv rs
    (∀ i, Bound hash a p h (weights w) i (offers i) (ts i)) ∧
    ∃ s : Session src db, s.x = y ∧ s.files = weights w ∧ s.m = digest p.registry ∧
      s.pin = digest p.catalog ∧ s.bytes = WireOctets.view a.catalog ∧ s.data = entries ∧
      s.req = digest ∘ p.requests ∧ s.tokens = ids ∧
      s.raw = (fun i => WireOctets.view (offers i).body) ∧ s.panels = (fun i => (rs i).panels) ∧
      FixedModel.Faithful s ∧
      ∃ reg : Registered db (ModelImage.embeddingRoot s.x) u,
        ∀ (rot : RotaryWords.Table) (ranges : List UnaryRuns.Range)
          (members : Fin 5 → List ByteArray)
          (scans : Fin 5 → Scan ProjectionBlock.Vec (FourLayers.Four ProjectionBlock.History)),
          let ops := RmsRow.operators rot ranges
          let program' := program s ops u reg
          scan program' hash members = some scans →
          (∀ b, log (scans b).paths ⊆ db) →
          replay hash (tape ++ calls scans) = true ∧ log (tape ++ calls scans) ⊆ db ∧
          (tape ++ calls scans).length ≤ PublicReceiver.perSession ∧
          (calls scans).length = 92070 ∧
          (∀ b, (members b).length = 1023 ∧ (scans b).input.map List.length =
            List.replicate 31 32 ++ [31]) ∧
          ∃ traces : ∀ b, Trace s program' b,
            Aligned traces scans ∧ Result s ops u reg traces := by
  intro y src u tape
  obtain ⟨reg,seen,built,session⟩ := registered ok
  obtain ⟨s,img,files,rg,pin,data,correct,req,tok,body,panels,faithful,auth,accept⟩ :=
    DecoderSession.served good reg seen session
  refine ⟨built,s,img,files,rg,pin,data,correct,req,tok,?_,panels,faithful,auth,?_⟩
  · rw [body]
    exact funext fun i => congrArg WireOctets.view (built i).2.2.1
  intro rot ranges members scans ops program' passed known
  choose plans _ _ applied using fun b =>
    ProjectionOrder.resolved (SessionScan.collected passed b)
  exact accept rot ranges members plans scans applied known

end
end OrderedReader
