import ProductInputs
import CausalEvaluation

/-! Transport the registered tile model along the decoded coordinate lengths. -/
namespace ProductTable
open M31Tower (E16)
open FieldStream (Block Tape)
open CausalEvaluation (Coordinates)
open DecodedProjection (Tile model)
open TableShape (geometry Model)
open JointPrefix (zeros)
open ProductEvents (polynomial word)
open WireOctets (view)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def place (d : Tile) (z : E16) (a b c : List E16) : Option (Coordinates d) :=
  if ready : a.length = (zeros d.low).length ∧ b.length = (zeros d.high).length ∧
      c.length = (zeros d.pos).length ∧ d.width + a.length = 18 then
    let shape := TableShape.same ready.1 ready.2.1 ready.2.2.1
    let t := fun g => Model d.positions d.width (Fin d.ranks) g
    let eq := congrArg t shape.symm
    some ⟨a,b,c,z,cast eq (model d),ready.1,ready.2.1,ready.2.2.1,
      cast_heq _ _,ready.2.2.2⟩
  else none

def load (d : Tile) (raw : ByteArray) (prev : Block) (calls : Tape) := do
  let (vs,h,k,r,z,(a,b,c),out) ← ProductInputs.start d.low d.high d.pos d.positions raw prev calls
  let data ← place d z a b c
  return (vs,h,k,r,data,out)

theorem received {d : Tile} {raw : ByteArray} {prev h : Block} {calls r : Tape} {i : ℕ}
    {vs : List E16} {data : Coordinates d} {out : ProductStream.Result}
    (ok : load d raw prev calls = some (vs,h,i,r,data,out)) :
    MixInputs.scan (MixStream.schedule data.lo.length (data.lo++data.hi).length d.positions)
      prev 330 calls = some (vs,h,i,r) ∧
    ∀ (p : OpeningWire.Payload) tail,
      OpeningWire.decode (d.low+d.high+d.pos) (view raw) = some (p,tail) →
        ProductStream.check (polynomial p.q) (word data.z) (ProductRounds.pairs p.pairs)
          (((data.lo++data.hi)++data.pos).map word) (word p.endValue) h i r = some out := by
  simp only [load,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨xs,g,j,t,z,⟨a,b,c⟩,res⟩,next,w,put,eq⟩ := ok
  cases eq
  dsimp only at put
  unfold place at put
  split at put
  · cases put
    exact (ProductInputs.joined next).2.2.2
  · contradiction

end
end ProductTable
