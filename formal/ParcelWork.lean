import ParcelInputs

/-! Supply each PCS work record with the addresses and values extracted
from the actual checked segment. The remaining fields describe arithmetic
and logged root and symbol hashes. -/
namespace ParcelWork
open FieldStream (Block)
open ChallengeFrames (digest)
open JointInputs (History)
open HashDependencies (Digest)
open M31Tower (E16)
open OracleAddress (Address)
open OpeningReplay (State Width points)
open RowBindings (Index coded)
open SuffixStream (Trace)
open SuffixReplay (plan Bound)
open SuffixWire (Step Data triples)
open ColumnCells (Column)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {db : History} {src h : ℕ} {a : BaseColumns.Shape h} {e : Trace}
    {k : Fin 4} {r : Digest}

def indices {v : Data (plan a k e)} (ok : Bound db src a k r e v) :
    List (Index (Width k)) :=
  (FoldStream.plan e.draws).attach.map
    (fun t => ⟨t.val,(ParcelInputs.fixed ok).order.range t.val t.property⟩)

theorem mapped {v : Data (plan a k e)} (ok : Bound db src a k r e v) :
    (indices ok).map Fin.val = FoldStream.plan e.draws := by
  simp [indices,List.map_map,Function.comp_def]

abbrev Inputs (db : History) (src : ℕ) {j : Fin 4} (r : Digest)
    (source : LinkedSuffix.Source j) {p : SuffixWire.Plan} (v : Data p) :=
  Σ xs, ParcelInputs.result db src (j := j) r source (p := p) v xs

def first {d : DecodedProjection.Tile} {b : CausalEvaluation.Coordinates d}
    {shape : BaseColumns.Shape b.hi.length} {v : Data (plan shape 0 e)}
    (reg : ParcelInputs.Registered db src b shape r)
    (hist : History) (z : E16) (out : Digest) (n : ℕ) (ok : Bound db src shape 0 r e v) :
    Inputs db src (j := 0) r (b.report hist z out n).initial.src (p := plan shape 0 e) v :=
  ⟨indices ok, ParcelInputs.base reg hist z out n _ (mapped ok) ok⟩

variable {j : Fin 3} {p : SuffixWire.Plan} {start size : ℕ}
    {state : State Address E16 j.castSucc (size+1+4)} {parcel : Step p}

def later (w : FoldLevel.Work db src start j r state parcel)
    {v : Data (plan CellReplay.folded j.succ e)}
    (ok : Bound db src CellReplay.folded j.succ parcel.1 e v) :
    Inputs db src (j := j.succ) parcel.1 (FoldLevel.next w).src
      (p := plan CellReplay.folded j.succ e) v :=
  ⟨indices ok, ParcelInputs.follow w _ (mapped ok) ok⟩

structure Level (start : ℕ) (j : Fin 3) (st : State Address E16 j.castSucc (size+1+4))
    (parcel : Step p) (x : Inputs db src (j := j.castSucc) r st.src (p := p) parcel.2.1) where
  β : Fin x.1.length → E16
  zs : Fin 4 → E16
  value : E16
  z : Address
  w : Address
  root : Block
  symbols : Block
  rows : List E16
  weights : List E16
  barrier : z.val = PcsFrames.transition src start j r parcel.1
    (PcsFrames.state rows weights st.value)
  bound : (z,digest root) ∈ db
  cells : w.val = PcsSymbols.encoded j x.2.val
  hashed : (w,digest symbols) ∈ db
  check : SuffixWire.run (PcsLevel.running st.value x.2.val β)
    (List.ofFn (triples parcel.2.2)) (points zs) = some value

def work {x : Inputs db src (j := j.castSucc) r state.src (p := p) parcel.2.1}
    (ans : Level start j state parcel x) : FoldLevel.Work db src start j r state parcel :=
  ⟨x.1,x.2.val,ans.β,ans.zs,ans.value,ans.z,ans.w,ans.root,ans.symbols,ans.rows,
    ans.weights,ans.barrier,ans.bound,x.2.property,ans.cells,ans.hashed,ans.check⟩

structure Final (st : State Address E16 3 6) (coeff : Column 64)
    (parcel : Data p) (x : Inputs db src (j := 3) r st.src (p := p) parcel) where
  z : Address
  root : Block
  rows : List E16
  weights : List E16
  nr : rows.length = 16
  nw : weights.length = 64
  barrier : z.val = PcsFrames.terminal src r (PcsFrames.state rows weights st.value) coeff
  bound : (z,digest root) ∈ db
  check : st.value = IndexedSteps.dot st.weights coeff
  cells : ∀ i, x.2.val i = coded PublicCircle.embed (Width 3) 6 coeff (x.1.get i)

def finish {st : State Address E16 3 6} {coeff : Column 64} {v : Data p}
    {x : Inputs db src (j := 3) r st.src (p := p) v}
    (ans : Final (p := p) st coeff v x) : FoldLevel.End db src r st coeff v :=
  ⟨x.1,ans.z,ans.root,ans.rows,ans.weights,ans.nr,ans.nw,ans.barrier,ans.bound,
    ans.check,x.2.val,x.2.property,ans.cells⟩

theorem chosen {x : Inputs db src (j := j.castSucc) r state.src (p := p) parcel.2.1}
    (ans : Level start j state parcel x) :
    (work ans).xs = x.1 ∧ (work ans).vs = x.2.val := ⟨rfl,rfl⟩

theorem last {st : State Address E16 3 6} {coeff : Column 64} {v : Data p}
    {x : Inputs db src (j := 3) r st.src (p := p) v} (ans : Final (p := p) st coeff v x) :
    (finish ans).xs = x.1 ∧ (finish ans).vs = x.2.val := ⟨rfl,rfl⟩

end
end ParcelWork
