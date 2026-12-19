import CausalTape
import OrderedReader

/-! No caller-supplied digests, calls or query locations. Generate
the challenges from the opening and candidate arithmetic bytes.
Require the seven byte strings and answers to equal the messages
checked by the original arithmetic reader on that same opening. -/
namespace CausalReceipt
open FieldStream (Block Tape)
open ChallengeReplay (log)
open QueryStream (Hash replay)
open JointInputs (History)
open TileInputs (Tile model)
open SessionInputs (Files Pins Entries)
open SessionScan (Reports collect)
open ModelInputs (Data weights)
open FrozenDecoder (table)
open OrderedCohorts (batches)
open SessionHash (descriptor shape Sealed Bound)
noncomputable section
set_option maxHeartbeats 1650000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

structure Proposal where
  worker : Fin 4
  parts : List PanelInputs.Packet
  body : ByteArray
  arithmetic : CausalDraw.Inputs
  salt : ℕ → Block

def Proposal.offer (o : Proposal) (states : FoldBody.States) : SessionHash.Offer :=
  ⟨o.worker,o.parts,o.body,states,o.salt⟩

structure Output where
  tile : Tile
  states : FoldBody.States
  calls : Tape

def issue (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (files : WeightRows.Files) (i : Fin 336) (o : Proposal) : Option Output := do
  let src := WeightBasis.sources (model a h) files i
  let d := descriptor hash a p h i
  let ps := PanelInputs.panels hash d 0 o.parts
  let (_,pre) ← PanelSeal.endState hash d ps
  let rows := (batches o.worker src d ps).flatten
  let base := table src rows
  let fuel := 2^64-331
  let (_,_,_,l,t,_,v,j) ← ProductPrefix.build hash base o.body pre fuel
  let out ← CausalTape.issue hash d.src d.first (shape a h i) d.root o.arithmetic
    (fuel-(l++t).length) v j (base.low+base.high+base.pos) o.body
  return ⟨⟨o.worker,o.parts,o.body,l++t++out.transcript,o.salt⟩,out.states,out.calls⟩

variable {db : History} {hash : Hash} {a : Files} {p : Pins}
    {h : a.registry.size = 569653} {w : Data} {inv : Block} {ts : Fin 336 → Tile}
    {files : WeightRows.Files} {i : Fin 336} {o : Proposal} {out : Output}

theorem issued (ok : issue hash a p h files i o = some out) :
    out.calls.length = 7 ∧ replay hash out.calls = true ∧
    SessionHash.generate hash a p h files i (o.offer out.states) = some out.tile := by
  simp only [issue,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨_,_⟩,front,⟨_,_,_,_,_,_,_,_⟩,prefixOk,_,causal,eq⟩ := ok
  cases eq
  obtain ⟨len,seen,_,_,_,_,end_⟩ := CausalTape.issued causal
  refine ⟨len,seen,?_⟩
  simp only [SessionHash.generate,ReceiptHash.build,bind,Option.bind_eq_some_iff]
  exact ⟨_,front,_,⟨_,prefixOk,_,end_,rfl⟩,rfl⟩

def offers (proposals : Fin 336 → Proposal) (xs : Fin 336 → Output) :=
  fun i => (proposals i).offer (xs i).states

def register (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (w : Data) (inv : Block) (db : History) (salt : ℕ → Block)
    (proposals : Fin 336 → Proposal) :
    Option ((Fin 336 → Output) × Sealed a p (weights w) h db hash) := by
  classical
  exact do
    let xs ← collect (fun i => issue hash a p h (weights w) i (proposals i))
    let reports ← OrderedReader.register hash a p h w inv db salt (offers proposals xs)
    guard (∀ i, (xs i).calls = (reports.2.2.2 i).barriers)
    return (xs,reports)

theorem registered {salt : ℕ → Block} {proposals : Fin 336 → Proposal}
    {xs : Fin 336 → Output} {rs : Reports a p (weights w) h db ts hash}
    {entries : Entries} {ids : Fin 5 → List ℕ}
    (ok : register hash a p h w inv db salt proposals = some (xs,⟨ts,entries,ids,rs⟩)) :
    OrderedReader.register hash a p h w inv db salt (offers proposals xs) =
      some ⟨ts,entries,ids,rs⟩ ∧
    ∀ i, issue hash a p h (weights w) i (proposals i) = some (xs i) ∧
      (xs i).tile = ts i ∧ (xs i).calls = (rs i).barriers ∧
      (xs i).calls.length = 7 ∧ replay hash (xs i).calls = true ∧
      log (xs i).calls ⊆ db ∧ Bound hash a p h (weights w) i (offers proposals xs i) (ts i) := by
  simp only [register,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨_,collected,_,seen,⟨⟩,matched,eq⟩ := ok
  cases eq
  simp [guard] at matched
  have bound := (OrderedReader.registered seen).2.2.1
  refine ⟨seen,fun i => ?_⟩
  have made := SessionScan.collected collected i
  obtain ⟨len,played,exactTile⟩ := issued made
  refine ⟨made,?_,matched i,len,played,?_,bound i⟩
  · simp only [OrderedReader.register,bind,Option.bind_eq_some_iff] at seen
    obtain ⟨⟨⟩,_,seen⟩ := seen
    split at seen
    · simp only [Option.bind_eq_some_iff] at seen
      obtain ⟨_,found,_,_,eq⟩ := seen
      cases eq
      exact Option.some.inj (exactTile.symm.trans (SessionScan.collected found i))
    · contradiction
  · rw [matched i]
    exact ((QueryReplay.split _ _).mp (rs i).valid.logged).2

end
end CausalReceipt
