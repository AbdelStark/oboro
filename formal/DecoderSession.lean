import ProjectionRead

/-! Derive all five feedback traces from the ordered replies and
the checked panel answers at the same fixed model and tape. -/
namespace DecoderSession
open DecoderObserved (Scan run)
open FrozenDecoder (Source)
open ArchiveTape (Session Answer)
open ArchiveSession (Program Trace)
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open QueryStream (Hash replay)
open JointInputs (History)
open TileInputs (Tile model)
open SessionInputs (Files Pins Entries)
open SessionScan (Reports)
open ModelInputs (Data weights complete)
open EmbeddingStream (row tree)
open EmbeddingPaths (Registered)
open LayerSchedule (program Result)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {src : Fin 336 → Source} {db : History} {hash : Hash}
    {s : Session src db} {R H : Type} {n : ℕ} {pg : Program s n R H}
    {parts : Fin 5 → List ByteArray} {us : Fin 5 → List ℕ}
    {runs : Fin 5 → Scan R H}

def calls (runs : Fin 5 → Scan R H) : Tape :=
  (List.finRange 5).flatMap (fun b => (runs b).paths)

def Aligned (traces : ∀ b, Trace s pg b) (runs : Fin 5 → Scan R H) :=
  ∀ b, (traces b).input = (runs b).input ∧ (traces b).output = (runs b).output ∧
    (traces b).ts = (runs b).states ∧ (traces b).pre = (s.tokens b).take 511 ∧
    (traces b).reply = (s.tokens b).drop 512 ∧ (traces b).observed.trace = (runs b).queries

theorem received
    (ok : ∀ b, run pg hash b (parts b) (us b) = some (runs b))
    (seen : ∀ b, log (runs b).paths ⊆ db)
    (checked : ∀ b q, q ∈ (runs b).queries → Answer s b q.1 q.2) :
    (calls runs).length = 92070 ∧ replay hash (calls runs) = true ∧ log (calls runs) ⊆ db ∧
    (∀ b, (parts b).length = 1023 ∧ (runs b).input.map List.length =
      List.replicate 31 32 ++ [31]) ∧
    ∃ traces : ∀ b, Trace s pg b, Aligned traces runs := by
  have one := fun b => DecoderObserved.trace (ok b) (seen b) (checked b)
  have joined (js : List (Fin 5)) :
      let t := js.flatMap (fun b => (runs b).paths)
      t.length = 18414 * js.length ∧ replay hash t = true ∧ log t ⊆ db := by
    induction js with
    | nil =>
      refine ⟨rfl,rfl,?_⟩
      intro _ h
      cases h
    | cons b bs ih =>
      have hit := one b
      dsimp only at ih ⊢
      rw [List.flatMap_cons,List.length_append,hit.2.1,ih.1,
        List.length_cons,Nat.mul_succ,Nat.add_comm,QueryStream.appended,hit.2.2.1,
        ih.2.1,QueryReplay.split]
      exact ⟨rfl,rfl,seen b,ih.2.2⟩
  have recs := joined (List.finRange 5)
  have count := recs.1
  rw [List.length_finRange] at count
  choose traces h using fun b => (one b).2.2.2.2
  exact ⟨count,recs.2.1,recs.2.2,fun b => ⟨(one b).1,(one b).2.2.2.1⟩,traces,h⟩

variable {a : Files} {p : Pins} {h : a.registry.size = 569653} {w : Data}
    {inv : Block} {ts : Fin 336 → Tile} {rs : Reports a p (weights w) h db ts hash}
    {entries : Entries} {ids : Fin 5 → List ℕ} {salt : ℕ → Block}

theorem allowance (rs : Reports a p (weights w) h db ts hash)
    (n : (tree hash w.embedding salt).2.length = 262143)
    (m : (calls runs).length = 92070) :
    (EmbeddingInputs.ledger (w := w) salt inv rs ++ calls runs).length ≤
      PublicReceiver.perSession := by
  rw [List.length_append,m,EmbeddingInputs.ledger,List.length_append,n,complete,
    List.length_append,ModelInputs.count]
  have budget := SessionScan.allowance rs (extra := 294+262143+92070) (by decide)
  omega

/-- No externally supplied split, group inputs, feedback evidence
or decoder trace. The plan carries only addresses and input
words. Read each answer and compare the resulting trace. -/
theorem served (good : FixedModel.Correct (weights w) db)
    (registered : EmbeddingStream.check hash w.embedding salt
      (BarrierChain.block (ModelImage.embeddingRoot (model a h))) = true)
    (seen : log (tree hash w.embedding salt).2 ⊆ db)
    (ok : ModelInputs.run hash a p h w inv db ts = some (entries,ids,rs)) :
    let y := model a h
    let src := WeightBasis.sources y (weights w)
    let u := row w.embedding
    let tape := EmbeddingInputs.ledger (w := w) salt inv rs
    ∃ s : Session src db, s.x = y ∧ s.files = weights w ∧ s.m = digest p.registry ∧
      s.pin = digest p.catalog ∧ s.bytes = WireOctets.view a.catalog ∧ s.data = entries ∧
      s.req = digest ∘ p.requests ∧ s.tokens = ids ∧
      s.raw = (fun i => WireOctets.view (ts i).body) ∧ s.panels = (fun i => (rs i).panels) ∧
      FixedModel.Faithful s ∧
      ∃ reg : Registered db (ModelImage.embeddingRoot s.x) u,
        ∀ (rot : RotaryWords.Table) (ranges : List UnaryRuns.Range)
          (members : Fin 5 → List ByteArray) (plans : Fin 5 → List ProjectionRead.Request)
          (scans : Fin 5 → Scan ProjectionBlock.Vec (FourLayers.Four ProjectionBlock.History)),
          let ops := RmsRow.operators rot ranges
          let program' := program s ops u reg
          (∀ b, ProjectionRead.scan program' hash b (members b) (plans b) = some (scans b)) →
          (∀ b, log (scans b).paths ⊆ db) →
          replay hash (tape ++ calls scans) = true ∧ log (tape ++ calls scans) ⊆ db ∧
          (tape ++ calls scans).length ≤ PublicReceiver.perSession ∧
          (calls scans).length = 92070 ∧
          (∀ b, (members b).length = 1023 ∧ (scans b).input.map List.length =
            List.replicate 31 32 ++ [31]) ∧
          ∃ traces : ∀ b, Trace s program' b,
            Aligned traces scans ∧ Result s ops u reg traces := by
  intro y src u tape
  obtain ⟨_,_,play,sub,_,s,img,files,rg,pin,data,correct,req,tok,body,panels,faithful,reg,
    result⟩ := EmbeddingInputs.served good registered seen ok
  refine ⟨s,img,files,rg,pin,data,correct,req,tok,body,panels,faithful,reg,?_⟩
  intro rot ranges members plans scans ops program' accepted known
  choose us accept checked using fun b => ProjectionRead.resolved (accepted b)
  obtain ⟨len,played,logHere,groups,traces,rel⟩ := received accept known checked
  have n := (EmbeddingInputs.registration registered seen).2.2.1
  refine ⟨?_,(QueryReplay.split _ _).mpr ⟨sub,logHere⟩,
    allowance (w := w) rs n len,len,groups,traces,rel,result rot ranges traces⟩
  rw [QueryStream.appended,played,Bool.and_true]
  exact play

end
end DecoderSession
