import BarrierReplay

/-! Compute the seven extra calls in order. Only membership in the ambient
oracle history needs to be attached after generating the list. -/
namespace BarrierChain
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key log)
open JointInputs (History)
open HashDependencies (Digest)
open M31Tower (E16)
open OracleAddress (Address)
open OpeningReplay (State Width)
open SuffixWire (Step Data)
open SuffixReplay (Linked Plans)
open SuffixStream (Trace)
open ParcelWork (Inputs first later work)
open BarrierLevel (Evaluation Terminal state data level high folded)
open DrawStream (Draws Path trace)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def address (d : Digest) : Address :=
  ⟨List.ofFn d,by rw [List.length_ofFn]; decide⟩

def block (d : Digest) : Block :=
  ⟨FrozenDecoder.bytes (address d),by
    have size (a : Address) : (FrozenDecoder.bytes a).size = a.val.length/8 := by
      simp [ByteArray.size,FrozenDecoder.bytes]
    rw [size]
    change (List.ofFn d).length/8 = 64
    rw [List.length_ofFn]⟩

theorem decoded (d : Digest) : digest (block d) = d := by
  have align : TranscriptHistory.Valid (address d).val := by
    simp only [TranscriptHistory.Valid,address,List.length_ofFn]; decide
  have eq := WireOctets.decode align
  change WireOctets.view (block d).val = List.ofFn d at eq
  rw [ChallengeFrames.block] at eq
  exact List.ofFn_injective eq

theorem recovered (b : Block) : block (digest b) = b :=
  ChallengeFrames.distinct (decoded _)

noncomputable section

variable {db : History} {src start size : ℕ} {j : Fin 3} {p : SuffixWire.Plan}
    {r : Digest} {st : State Address E16 j.castSucc (size+1+4)} {v : Step p}
    {rows : List E16} {s : FoldStream.Step} {hash : QueryStream.Hash}
    {x : Inputs db src (j := j.castSucc) r st.src (p := p) v.2.1}

def pair (src start : ℕ) (j : Fin 3) (old new : Digest) (rows weights : List E16)
    (a : E16) {n : ℕ} (vs : Fin n → E16) (msg : FoldStream.Step) :=
  BarrierStream.step src start j (block old) (block new) (state rows weights a)
    n (data (List.ofFn vs)) msg.root msg.symbols

structure Stage (hash : QueryStream.Hash) (start : ℕ) (j : Fin 3)
    (a : State Address E16 j.castSucc (size+1+4))
    (parcel : Step p) (x : Inputs db src (j := j.castSucc) r a.src (p := p) parcel.2.1)
    (rows : List E16) (msg : FoldStream.Step) where
  tape : Tape
  β : Fin x.1.length → E16
  zs : Fin 4 → E16
  value : E16
  step : BarrierBuffer.accept hash
    (pair src start j r parcel.1 rows (List.ofFn a.weights) a.value x.2.val msg) = some tape
  computed : FoldSums.check a.value x.2.val parcel.2.2 msg = some (β,zs,value)

def batch (hash : QueryStream.Hash) (start : ℕ) (j : Fin 3)
    (a : State Address E16 j.castSucc (size+1+4))
    (parcel : Step p) (x : Inputs db src (j := j.castSucc) r a.src (p := p) parcel.2.1)
    (rows : List E16) (msg : FoldStream.Step) :
    Option (Stage hash start j a parcel x rows msg) :=
  match h : BarrierBuffer.accept hash
      (pair src start j r parcel.1 rows (List.ofFn a.weights) a.value x.2.val msg) with
  | none => none
  | some tape =>
    match done : FoldSums.check a.value x.2.val parcel.2.2 msg with
    | none => none
    | some (β,zs,y) => some ⟨tape,β,zs,y,h,done⟩

def ready (u : Stage hash start j st v x rows s) (sub : log u.tape ⊆ db) :
    Evaluation hash start j st v x rows s :=
  ⟨block r,block v.1,u.tape,u.β,u.zs,u.value,decoded r,decoded v.1,u.step,sub,u.computed⟩

def frame (_u : Stage hash start j st v x rows s) :=
  key (BarrierStream.transition src start j (block r) (block v.1)
    (state rows (List.ofFn st.weights) st.value))

theorem pointer (u : Stage hash start j st v x rows s) :
    ReachableColumns.get (frame u).val 145 = v.1 := by
  have ok := (BarrierBuffer.checked u.step).1
  unfold pair at ok
  have eq := (BarrierMessages.linked (BarrierLevel.encoded (List.ofFn x.2.val))
    ok (BarrierLevel.room u.step) (db := log u.tape) (fun _ h => h)).1
  rw [frame,eq,decoded,decoded]
  exact (PcsFrames.pointers _).2

def advance (u : Stage hash start j st v x rows s) :=
  LinkedSuffix.advance st src (frame u) x.1 u.β u.zs u.value

def follow (u : Stage hash start j st v x rows s) {e : Trace}
    {parcel : Data (SuffixReplay.plan CellReplay.folded j.succ e)}
    (ok : SuffixReplay.Bound db src CellReplay.folded j.succ v.1 e parcel) :
    Inputs db src (j := j.succ) v.1 (advance u).src
      (p := SuffixReplay.plan CellReplay.folded j.succ e) parcel :=
  ⟨ParcelWork.indices ok,ParcelInputs.successor (frame u) u.zs _
    (ParcelWork.mapped ok) (pointer u) ok⟩

def finish (hash : QueryStream.Hash) (src : ℕ) (old : Digest)
    (a : State Address E16 3 6) (zs : Fin 4 → E16) (coeff : ColumnCells.Column 64)
    {n : ℕ} (indices : Fin n → RowBindings.Index 8) (values : Fin n → E16)
    (root : Block) : Option Tape :=
  if TerminalLoop.check a.value a.weights coeff indices values then
    BarrierBuffer.accept hash (BarrierStream.finish src (block old)
      (state (folded zs) (List.ofFn a.weights) a.value) (data (List.ofFn coeff)) root)
  else none

variable {d : DecodedProjection.Tile} {b : CausalEvaluation.Coordinates d}
    {shape : BaseColumns.Shape b.hi.length} {u : Block}
    {e f g h : Trace} {parcels : Plans shape e f g h}

def run (hash : QueryStream.Hash) (start : ℕ)
    (reg : ParcelInputs.Registered db src b shape (digest u))
    (hist : History) (z : E16) (out : Digest) (n : ℕ)
    (link : Linked db src u shape e f g h parcels)
    (sa sb sc : FoldStream.Step) (root : Block) : Option Tape := do
  let a ← batch hash start 0 (size := 13) (p := SuffixReplay.plan shape 0 e)
    (b.report hist z out n).initial parcels.1 (first reg hist z out n link.first) (high b shape) sa
  let c ← batch hash start 1 (size := 9) (p := SuffixReplay.plan CellReplay.folded 1 f)
    (advance a) parcels.2.1 (follow a link.second) (folded a.zs) sb
  let t ← batch hash start 2 (size := 5) (p := SuffixReplay.plan CellReplay.folded 2 g)
    (advance c) parcels.2.2.1 (follow c link.third) (folded c.zs) sc
  let endData := follow t link.last
  let tape ← finish hash src parcels.2.2.1.1 (advance t) t.zs parcels.2.2.2.1
    endData.1.get endData.2.val root
  return a.tape ++ c.tape ++ t.tape ++ tape

theorem recorded {hist : History} {z : E16} {out : Digest} {n : ℕ}
    {reg : ParcelInputs.Registered db src b shape (digest u)}
    {link : Linked db src u shape e f g h parcels}
    {sa sb sc : FoldStream.Step} {root : Block} {extra : Tape}
    (ok : run hash start reg hist z out n link sa sb sc root = some extra)
    (sub : log extra ⊆ db) :
    BarrierReplay.Recorded hash start reg hist z out n link sa sb sc root extra := by
  simp only [run,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at ok
  obtain ⟨a,_,c,_,t,_,last,done,rfl⟩ := ok
  simp only [log,List.map_append,List.append_subset] at sub
  obtain ⟨⟨⟨ha,hc⟩,ht⟩,hl⟩ := sub
  unfold finish at done
  split at done
  next yes =>
    let a' := ready a ha
    let c' := ready c hc
    let t' := ready t ht
    let last' : Terminal hash (p := SuffixReplay.plan CellReplay.folded 3 h)
        (advance t) parcels.2.2.2.1 parcels.2.2.2.2 (follow t link.last) t.zs root :=
      ⟨block _,last,decoded _,done,hl,yes⟩
    refine ⟨a',?_⟩
    dsimp only [advance,follow,FoldLevel.next,ParcelWork.later,ParcelInputs.follow,ParcelWork.work,
      level,ready,frame,a'] at c' ⊢
    refine ⟨c',?_⟩
    dsimp only [advance,follow,FoldLevel.next,ParcelWork.later,ParcelInputs.follow,ParcelWork.work,
      level,ready,frame,c'] at t' ⊢
    refine ⟨t',?_⟩
    dsimp only [advance,follow,FoldLevel.next,ParcelWork.later,ParcelInputs.follow,ParcelWork.work,
      level,ready,frame,t'] at last' ⊢
    exact ⟨last',rfl⟩
  next => cases done

end
end
end BarrierChain
