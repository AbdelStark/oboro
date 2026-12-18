import EmbeddingStream
import ModelInputs

/-! Replace the embedding registration premise by the complete public
tree over the raw tensor on the model enrollment ledger. -/
namespace EmbeddingInputs
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open EmbeddingPaths (Row cells Registered Pin)
open EmbeddingStream (row tree)
open QueryStream (Hash replay)
open JointInputs (History)
open TileInputs (Tile model)
open SessionInputs (Files Pins Entries)
open SessionScan (Reports)
open ArchiveTape (Session)
open ArchiveSession (Trace)
open LayerSchedule (program Result)
open ModelInputs (Data weights complete)
open WireOctets (view)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

def shape : BaseColumns.Shape 12 := ⟨1,1,4096,by decide,by decide,by decide⟩

theorem leaf (x : ByteArray) (salt : ℕ → Block) :
    EmbeddingStream.message x salt =
      RootReplay.message shape 4 salt (fun j => cells (row x j)) := by
  funext j
  have eq (z : Fin 65536) : (z.val : M31Tower.F).val = z.val := by
    exact (ZMod.val_natCast M31Tower.p z.val).trans (Nat.mod_eq_of_lt
      (lt_trans z.isLt (by decide : 65536 < M31Tower.p)))
  have arr : RootReplay.values (a := shape) (cells (row x j)) =
      Array.ofFn (fun k : Fin 4096 => (row x j k).val) := by
    unfold RootReplay.values
    exact congrArg Array.ofFn (funext fun k => eq (row x j k))
  exact congrArg (RootStream.input (CellReplay.layout shape) 4 j (salt j)) arr.symm

variable {hash : Hash} {x : ByteArray} {salt : ℕ → Block} {db : History} {root : Block}

theorem registration (ok : EmbeddingStream.check hash x salt root = true)
    (seen : log (tree hash x salt).2 ⊆ db) :
    x.size = 1050673152 ∧ (∀ i j, GridBytes.mag (row x i j) < 32640) ∧
    (tree hash x salt).2.length = 262143 ∧ replay hash (tree hash x salt).2 = true ∧
    Registered db (digest root) (row x) := by
  obtain ⟨fin,matchRoot⟩ := Bool.and_eq_true_iff.mp ok
  have size := EmbeddingStream.extent fin
  have h := of_decide_eq_true matchRoot
  unfold tree at seen h ⊢
  rw [leaf] at seen h ⊢
  obtain ⟨n,auth⟩ := RootReplay.authenticated (by decide : 12 ≤ 18) h seen
  exact ⟨size.1,size.2,Nat.succ.inj n,
    TileInputs.baseCalls (by decide) shape 4 salt _ hash 17,auth⟩

variable {a : Files} {p : Pins} {h : a.registry.size = 569653} {w : Data}
    {inv : Block} {ts : Fin 336 → Tile} {rs : Reports a p (weights w) h db ts hash}
    {entries : Entries} {ids : Fin 5 → List ℕ}

def ledger (salt : ℕ → Block) (inv : Block) (rs : Reports a p (weights w) h db ts hash) :=
  (tree hash w.embedding salt).2 ++ complete (w := w) inv rs

/-- Registration and the session now use precisely the same embedding file.
The root is read from the pinned registry. No external row table occurs. -/
theorem served (good : FixedModel.Correct (weights w) db)
    (registered : EmbeddingStream.check hash w.embedding salt
      (BarrierChain.block (ModelImage.embeddingRoot (model a h))) = true)
    (seen : log (tree hash w.embedding salt).2 ⊆ db)
    (ok : ModelInputs.run hash a p h w inv db ts = some (entries,ids,rs)) :
    let y := model a h
    let src := WeightBasis.sources y (weights w)
    let u := row w.embedding
    let tape := ledger (w := w) salt inv rs
    Pin db (ModelImage.embeddingRaw y) (view w.embedding) ∧
    (∀ i j, GridBytes.mag (u i j) < 32640) ∧
    replay hash tape = true ∧ log tape ⊆ db ∧ tape.length ≤ PublicReceiver.perSession ∧
    ∃ s : Session src db, s.x = y ∧ s.files = weights w ∧ s.m = digest p.registry ∧
      s.pin = digest p.catalog ∧ s.bytes = view a.catalog ∧ s.data = entries ∧
      s.req = digest ∘ p.requests ∧ s.tokens = ids ∧
      s.raw = (fun i => view (ts i).body) ∧ s.panels = (fun i => (rs i).panels) ∧
      FixedModel.Faithful s ∧
      ∃ reg : Registered db (ModelImage.embeddingRoot s.x) u,
        ∀ (rot : RotaryWords.Table) (ranges : List UnaryRuns.Range)
          (traces : ∀ b, Trace s (program s (RmsRow.operators rot ranges) u reg) b),
          Result s (RmsRow.operators rot ranges) u reg traces := by
  intro y src u tape
  obtain ⟨_,fin,len,played,rows⟩ := registration registered seen
  rw [BarrierChain.decoded] at rows
  obtain ⟨raw,bodies,sub,_,s,r,files,rg,ct,data,entriesEq,req,tok,body,panels,faithful⟩ :=
    ModelInputs.served good ok
  have reg : Registered db (ModelImage.embeddingRoot s.x) u := by rw [r]; exact rows
  refine ⟨raw,fin,?_,(QueryReplay.split _ _).mpr ⟨seen,sub⟩,?_,s,r,files,rg,ct,data,entriesEq,
    req,tok,body,panels,faithful,reg,fun rot ranges => faithful.2 rot ranges u reg⟩
  · unfold tape ledger
    rw [QueryStream.appended,played,bodies]
    rfl
  · unfold tape ledger complete
    rw [List.length_append,List.length_append,len,ModelInputs.count,← Nat.add_assoc,Nat.add_comm]
    exact SessionScan.allowance rs (by decide)

end
end EmbeddingInputs
