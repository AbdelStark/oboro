import BarrierPayload
import CausalReceipt
import StateWeights

/-! Identify the arithmetic buffers supplied to the hash driver with
the ones computed by the semantic reader at every accepted stage. -/
namespace BarrierAnswer
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open JointInputs (History)
open HashDependencies (Digest)
open M31Tower (E16)
open OracleAddress (Address)
open OpeningReplay (State)
open SuffixWire (Step)
open SuffixReplay (Linked Plans)
open SuffixStream (Trace)
open ParcelWork (Inputs first)
open BarrierLevel (state data high folded)
open BarrierChain (Stage advance batch block follow finish run)
open BarrierPayload (emitted finalBytes)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {db : History} {src start size : ℕ} {j : Fin 3} {p : SuffixWire.Plan}
    {r : Digest} {st : State Address E16 j.castSucc (size+1+4)} {v : Step p}
    {rows : List E16} {s : FoldStream.Step} {hash : QueryStream.Hash}
    {x : Inputs db src (j := j.castSucc) r st.src (p := p) v.2.1}

def turn (_a : Stage hash start j st v x rows s) : CausalDraw.Turn :=
  ⟨state rows (List.ofFn st.weights) st.value, data (List.ofFn x.2.val)⟩

theorem pair (a : Stage hash start j st v x rows s) :
    a.tape = [(BarrierStream.transition src start j (block r) (block v.1) (turn a).data,s.root),
      (BarrierStream.symbols j x.1.length (turn a).values,s.symbols)] :=
  (BarrierStream.stepped (BarrierBuffer.checked a.step).1).1

def next (a : Stage hash start j st v x rows s) : ByteArray :=
  state (folded a.zs) (List.ofFn (advance a).weights) (advance a).value

theorem viaFull (a : Stage hash start j st v x rows s)
    (fits : size+1+4 ≤ OpeningReplay.Width j.castSucc) :
    next a = state (folded a.zs) (List.ofFn (StateWeights.full PublicCircle.embed size
      a.zs st.weights x.1.get a.β)) a.value :=
  (StateWeights.stored a fits).symm

variable {d : DecodedProjection.Tile} {b : CausalEvaluation.Coordinates d}
    {shape : BaseColumns.Shape b.hi.length} {u : Block}
    {e f g h : Trace} {parcels : Plans shape e f g h}

theorem recovered {hist : History} {z : E16} {out : Digest} {n : ℕ}
    {reg : ParcelInputs.Registered db src b shape (digest u)}
    {link : Linked db src u shape e f g h parcels}
    {sa sb sc : FoldStream.Step} {root : Block} {extra : Tape}
    (ok : run hash start reg hist z out n link sa sb sc root = some extra) :
    ∃ a, batch hash start 0 (size := 13) (p := SuffixReplay.plan shape 0 e)
      (b.report hist z out n).initial parcels.1 (first reg hist z out n link.first)
      (high b shape) sa = some a ∧
    ∃ c, batch hash start 1 (size := 9) (p := SuffixReplay.plan CellReplay.folded 1 f)
      (advance a) parcels.2.1 (follow a link.second) (folded a.zs) sb = some c ∧
    ∃ t, batch hash start 2 (size := 5) (p := SuffixReplay.plan CellReplay.folded 2 g)
      (advance c) parcels.2.2.1 (follow c link.third) (folded c.zs) sc = some t ∧
      BarrierPayload.read extra = some ⟨turn a,turn c,turn t,next t⟩ := by
  simp only [run,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at ok
  obtain ⟨a,ga,c,gc,t,gt,last,done,rfl⟩ := ok
  refine ⟨a,ga,c,gc,t,gt,?_⟩
  unfold finish at done
  split at done
  next =>
    obtain ⟨tail,_,len,_⟩ := BarrierStream.finished (BarrierBuffer.checked done).1
    rw [pair a,pair c,pair t,tail]
    simp only [List.cons_append,List.nil_append,BarrierPayload.read]
    rw [emitted,emitted,emitted,finalBytes _ _ _ _ len]
    rfl
  next => cases done

open CausalReceipt (Proposal Output)
open ModelInputs (weights)

variable {regFiles : SessionInputs.Files} {pins : SessionInputs.Pins}
    {sz : regFiles.registry.size = 569653} {model : ModelInputs.Data} {inv : Block}
    {ts : Fin 336 → TileInputs.Tile}

theorem supplied {files : WeightRows.Files} {i : Fin 336} {o : Proposal} {out : Output}
    (ok : CausalReceipt.issue hash regFiles pins sz files i o = some out) :
    BarrierPayload.read out.calls = some o.arithmetic := by
  simp only [CausalReceipt.issue,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨_,_⟩,_,⟨_,_,_,_,_,_,_,_⟩,_,_,causal,eq⟩ := ok
  cases eq
  exact BarrierPayload.issued causal

theorem registered {salt : ℕ → Block} {proposals : Fin 336 → Proposal}
    {xs : Fin 336 → Output}
    {rs : SessionScan.Reports regFiles pins (weights model) sz db ts hash}
    {entries : SessionInputs.Entries} {ids : Fin 5 → List ℕ}
    (ok : CausalReceipt.register hash regFiles pins sz model inv db salt proposals =
      some (xs,⟨ts,entries,ids,rs⟩)) (i : Fin 336) :
    BarrierPayload.read (rs i).barriers = some (proposals i).arithmetic := by
  obtain ⟨made,_,align,_⟩ := (CausalReceipt.registered ok).2 i
  rw [← align]
  exact supplied made

end
end BarrierAnswer
