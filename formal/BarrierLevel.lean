import BarrierMessages
import BarrierBuffer

/-! The running sum and the two oracle calls use a single checked input
parcel. The typed weight vector is the one carried by the recursive state. -/
namespace BarrierLevel
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (key fits log)
open JointInputs (History)
open HashDependencies (Digest)
open M31Tower (E16)
open OracleAddress (Address)
open OpeningReplay (State Width points)
open RowBindings (coded)
open SuffixWire (Step Data triples)
open ColumnCells (Column cells)
open ParcelWork (Inputs Level Final work)
open WireOctets (view)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {db : History} {src start size : ℕ} {j : Fin 3} {p : SuffixWire.Plan}
    {r : Digest} {st : State Address E16 j.castSucc (size+1+4)} {v : Step p}
    {rows : List E16} {s : FoldStream.Step}

variable {hash : QueryStream.Hash}

def data (vs : List E16) := BarrierBuffer.encode (vs.flatMap FieldDraw.encode)

theorem encoded (vs : List E16) : view (data vs) = cells vs := by
  rw [data,BarrierBuffer.encoded]
  exact ProductEvents.words vs

def state (rows weights : List E16) (value : E16) :=
  data rows ++ data weights ++ ProductEvents.word value

theorem stored (rows weights : List E16) (value : E16) :
    view (state rows weights value) = PcsFrames.state rows weights value := by
  rw [state,WireOctets.append,WireOctets.append,encoded,encoded,ProductEvents.word,
    ChallengeFrames.wire (ChallengeFrames.encoded value)]
  rfl

theorem room {u : Option Tape} {l : Tape} (ok : BarrierBuffer.accept hash u = some l) :
    fits l :=
  fun x m => (QueryStream.played.mp (BarrierBuffer.checked ok).2 x m).1

/-- Columns and symbols already come from the checked opening. -/
structure Evaluation (hash : QueryStream.Hash) (start : ℕ) (j : Fin 3) (a : State Address E16 j.castSucc (size+1+4))
    (parcel : Step p) (x : Inputs db src (j := j.castSucc) r a.src (p := p) parcel.2.1)
    (rows : List E16) (msg : FoldStream.Step) where
  old : Block
  new : Block
  tape : Tape
  β : Fin x.1.length → E16
  zs : Fin 4 → E16
  value : E16
  prev : digest old = r
  next : digest new = parcel.1
  step : BarrierBuffer.accept hash (BarrierStream.step src start j old new
    (state rows (List.ofFn a.weights) a.value) x.1.length (data (List.ofFn x.2.val))
    msg.root msg.symbols) = some tape
  sub : log tape ⊆ db
  mix : FoldEvents.weights β (List.finRange _) = msg.weights
  rounds : FoldEvents.rows (List.ofFn (triples parcel.2.2)) (points zs) = msg.rows
  check : SuffixWire.run (PcsLevel.running a.value x.2.val β)
    (List.ofFn (triples parcel.2.2)) (points zs) = some value

variable {x : Inputs db src (j := j.castSucc) r st.src (p := p) v.2.1}

def level (u : Evaluation hash start j st v x rows s) : Level start j st v x :=
  let verified := BarrierMessages.linked (encoded (List.ofFn x.2.val))
    (BarrierBuffer.checked u.step).1 (room u.step) u.sub
  {
    β := u.β
    zs := u.zs
    value := u.value
    z := key (BarrierStream.transition src start j u.old u.new (state rows (List.ofFn st.weights) st.value))
    w := key (BarrierStream.symbols j x.1.length (data (List.ofFn x.2.val)))
    root := s.root
    symbols := s.symbols
    rows := rows
    weights := List.ofFn st.weights
    barrier := by
      have eq := verified.1
      rw [u.prev,u.next,stored] at eq
      exact eq
    bound := verified.2.1
    cells := verified.2.2.1
    hashed := verified.2.2.2
    check := u.check
  }

theorem sent (u : Evaluation hash start j st v x rows s) :
    FoldLevel.data (work (level u)) = s := by
  change FoldStream.Step.mk s.root s.symbols (FoldEvents.weights u.β (List.finRange _))
    (FoldEvents.rows (List.ofFn (triples v.2.2)) (points u.zs)) = s
  rw [u.mix,u.rounds]

def high {d : DecodedProjection.Tile} (b : CausalEvaluation.Coordinates d)
    (shape : BaseColumns.Shape b.hi.length) : List E16 :=
  List.ofFn fun p : shape.Physical =>
    let t := shape.address p
    if t.1.val < shape.digits then b.z^t.1.val * CircleGenerator.eqRow b.hi t.2.val else 0

def folded (zs : Fin 4 → E16) : List E16 :=
  List.ofFn fun i : Fin 16 => CircleGenerator.eqRow (points zs) i.val

theorem lengths {d : DecodedProjection.Tile} (b : CausalEvaluation.Coordinates d)
    (shape : BaseColumns.Shape b.hi.length) (zs : Fin 4 → E16) :
    (high b shape).length = shape.height * 2^b.hi.length ∧ (folded zs).length = 16 :=
  ⟨List.length_ofFn,List.length_ofFn⟩

/-- The coefficient test is separate from authentication of the last root. -/
structure Terminal (hash : QueryStream.Hash) (a : State Address E16 3 6) (coeff : Column 64)
    (parcel : Data p) (x : Inputs db src (j := 3) r a.src (p := p) parcel)
    (zs : Fin 4 → E16) (root : Block) where
  old : Block
  tape : Tape
  prev : digest old = r
  ok : BarrierBuffer.accept hash (BarrierStream.finish src old
    (state (folded zs) (List.ofFn a.weights) a.value) (data (List.ofFn coeff)) root) = some tape
  sub : log tape ⊆ db
  check : a.value = IndexedSteps.dot a.weights coeff
  cells : ∀ i, x.2.val i = coded PublicCircle.embed (Width 3) 6 coeff (x.1.get i)

variable {a : State Address E16 3 6} {coeff : Column 64} {parcel : Data p}
    {y : Inputs db src (j := 3) r a.src (p := p) parcel}
    {zs : Fin 4 → E16} {root : Block}

def last (u : Terminal hash a coeff parcel y zs root) : Final a coeff parcel y :=
  let verified := BarrierMessages.last (encoded (List.ofFn coeff))
    (BarrierBuffer.checked u.ok).1 (room u.ok) u.sub
  {
    z := key (BarrierStream.terminal src u.old
      (state (folded zs) (List.ofFn a.weights) a.value) (data (List.ofFn coeff)))
    root := root
    rows := folded zs
    weights := List.ofFn a.weights
    nr := List.length_ofFn
    nw := List.length_ofFn
    barrier := by
      have eq := verified.1
      rw [u.prev,stored] at eq
      exact eq
    bound := verified.2
    check := u.check
    cells := u.cells
  }

theorem authenticated (u : Terminal hash a coeff parcel y zs root) :
    (last u).root = root ∧ (last u).weights = List.ofFn a.weights := ⟨rfl,rfl⟩

end
end BarrierLevel
