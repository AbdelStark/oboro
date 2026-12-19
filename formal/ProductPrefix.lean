import MixPrefix
import ProductHash
import ProductTable

/-! Derive the inputs to ProductTable directly from the panel digest
and registered dimensions, before reading any fold event. -/
namespace ProductPrefix
open M31Tower (E16)
open FieldStream (Block Tape)
open ProductStream (Result)
open QueryStream (Hash replay)
open ProductEvents (polynomial word)
open OpeningWire (Payload)
open CausalEvaluation (Coordinates)
open DecodedProjection (Tile)
noncomputable section
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {hash : Hash} {p : Payload} {pairs : ProductHash.Pairs}
    {prev last : Block} {n i k fuel : ℕ} {log tail : Tape} {out : Result}
    {z : E16} {zs : List E16} {label : ByteArray}

private theorem point (ok : ProductStream.draw "sumcheck".toUTF8 label (word z) prev n log =
    some (last,k,tail)) :
    ProductInputs.next label prev n log = some (z,last,k,tail) := by
  simp only [ProductInputs.next,bind,Option.bind_eq_some_iff]
  exact ⟨(_,_,_,_),ProductStream.drawn.mp ok,z,ChallengeFrames.encoded z,rfl⟩

private theorem walk :
    ProductStream.rounds pairs (zs.map word) prev n log = some out ↔
      ProductInputs.rounds pairs prev n log = some (zs,out) ∧ pairs.length = zs.length := by
  constructor
  · intro ok
    induction pairs generalizing zs prev n log with
    | nil =>
      cases zs with
      | nil => cases ok; exact ⟨rfl,rfl⟩
      | cons => contradiction
    | cons ab rest ih =>
      obtain ⟨a,b⟩ := ab
      cases zs with
      | nil => contradiction
      | cons x xs =>
        rw [List.map_cons,ProductStream.rounds] at ok
        simp only [bind,Option.bind_eq_some_iff] at ok
        obtain ⟨⟨u,i,s⟩,first,⟨v,j,t⟩,second,⟨w,m,r⟩,seen,steps⟩ := ok
        dsimp only at second seen steps
        obtain ⟨read,len⟩ := ih steps
        refine ⟨?_,congrArg Nat.succ len⟩
        rw [ProductInputs.rounds]
        simp only [bind,Option.bind_eq_some_iff]
        exact ⟨(_,_,_),first,(_,_,_),second,(x,w,m,r),point seen,(xs,out),read,rfl⟩
  · exact fun h => ProductInputs.paired h.1

theorem checked :
    ProductStream.check (polynomial p.q) (word z) (ProductRounds.pairs p.pairs)
        (zs.map word) (word p.endValue) prev n log = some out ↔
    ProductInputs.run p prev n log = some (z,zs,out) := by
  refine ⟨?_,ProductInputs.product⟩
  intro ok
  simp only [ProductStream.check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨u,i,s⟩,first,⟨v,j,t⟩,seen,⟨w,m,r⟩,steps,end_⟩ := ok
  dsimp only at seen steps end_
  simp only [ProductInputs.run,bind,Option.bind_eq_some_iff]
  exact ⟨(_,_,_),first,(z,v,j,t),point seen,(zs,w,m,r),(walk.mp steps).1,out,end_,rfl⟩

def run (hash : Hash) (p : Payload) (fuel : ℕ) (h : Block) (n : ℕ) :
    Option (E16 × List E16 × Result) := do
  let ((b,bs),out) ← ProductHash.issue hash (polynomial p.q)
    (ProductRounds.pairs p.pairs) (word p.endValue) fuel h n
  return (← ChallengeFrames.read b,← bs.mapM ChallengeFrames.read,out)

theorem encoded : run hash p fuel prev n = some (z,zs,out) ↔
    ProductHash.issue hash (polynomial p.q) (ProductRounds.pairs p.pairs)
      (word p.endValue) fuel prev n = some ((word z,zs.map word),out) := by
  simp only [run,bind,Option.bind_eq_some_iff]
  constructor
  · rintro ⟨⟨⟨b,bs⟩,res⟩,ok,x,first,xs,rest,eq⟩
    cases eq
    dsimp only at first rest
    rw [ChallengeFrames.canonical first,MixPrefix.unpack.mp rest] at ok
    exact ok
  · intro ok
    exact ⟨_,ok,z,ChallengeFrames.encoded z,zs,MixPrefix.unpack.mpr rfl,rfl⟩

theorem consumed (ok : run hash p fuel prev n = some (z,zs,last,k,log)) :
    log.length ≤ fuel ∧ n+log.length = k ∧ replay hash log = true ∧
    ∀ suffix, ProductInputs.run p prev n (log++suffix) = some (z,zs,last,k,suffix) := by
  obtain ⟨_,cap,count,seen,read⟩ := ProductHash.generated (encoded.mp ok)
  exact ⟨cap,count,seen,fun suffix => checked.mp (read suffix)⟩

theorem agreed (ok : ProductInputs.run p prev n log = some (z,zs,out)) :
    CallPair.Agrees hash (ProductHash.issue hash (polynomial p.q)
        (ProductRounds.pairs p.pairs) (word p.endValue)) (word z,zs.map word)
      (ProductStream.check (polynomial p.q) (word z) (ProductRounds.pairs p.pairs)
        (zs.map word) (word p.endValue)) := by
  have seen := checked.mpr ok
  simp only [ProductStream.check,bind,Option.bind_eq_some_iff] at seen
  obtain ⟨_,_,⟨v,j,t⟩,_,_,steps,_⟩ := seen
  apply ProductHash.product
  rw [List.length_map]
  exact (walk.mp steps).2

theorem recovered (ok : ProductInputs.run p prev n log = some (z,zs,last,k,tail))
    (seen : replay hash log = true) (room : k ≤ n+fuel) :
    ∃ t, log = t ++ tail ∧ run hash p fuel prev n = some (z,zs,last,k,t) := by
  obtain ⟨t,eq,built⟩ := (agreed ok).recovered (checked.mpr ok) seen room
  exact ⟨t,eq,encoded.mpr built⟩

variable {d : Tile} {raw : ByteArray} {vs : List E16} {h : Block}
    {a b rest : Tape} {data : Coordinates d}

def build (hash : Hash) (d : Tile) (raw : ByteArray) (prev : Block) (fuel : ℕ) := do
  let (vs,h,i,a) ← MixPrefix.issue hash
    (MixStream.schedule d.low (d.low+d.high) d.positions) fuel prev 330
  let (p,_) ← ProductInputs.front (d.low+d.high+d.pos) raw
  let (z,zs,last,k,b) ← run hash p (fuel-a.length) h i
  let (lo,hi,pos) ← ProductInputs.slices d.low d.high d.pos zs
  let data ← ProductTable.place d z lo hi pos
  return (vs,h,i,a,b,data,last,k)

theorem loaded (ok : build hash d raw prev fuel = some (vs,h,i,a,b,data,last,k)) :
    (a++b).length ≤ fuel ∧ 330+a.length = i ∧ i+b.length = k ∧
    replay hash (a++b) = true ∧
    ∀ suffix, ProductTable.load d raw prev ((a++b)++suffix) =
      some (vs,h,i,b++suffix,data,last,k,suffix) := by
  simp only [build,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨xs,u,n,t⟩,mix,⟨p,_⟩,front,⟨z,zs,v,j,r⟩,product,⟨lo,hi,pos⟩,parts,b',place,eq⟩ := ok
  cases eq
  dsimp only at product parts place
  obtain ⟨_,cap,endAt,seen,first⟩ := MixPrefix.consumed mix
  obtain ⟨space,count,played,read⟩ := consumed product
  refine ⟨by simp only [List.length_append]; omega,endAt,count,?_,?_⟩
  · rw [QueryStream.appended,seen,played]; rfl
  · intro suffix
    rw [List.append_assoc]
    simp only [ProductTable.load,ProductInputs.start,bind,Option.bind_eq_some_iff]
    exact ⟨(_,_,_,_,_,_,_),⟨(_,_,_,_),first _,_,front,(_,_,_),read _,
      (_,_,_),parts,rfl⟩,_,place,rfl⟩

theorem reconstructed (ok : ProductTable.load d raw prev log =
      some (vs,h,i,rest,data,last,k,tail))
    (seen : replay hash log = true) (room : k ≤ 330+fuel) :
    ∃ a b, log = a ++ rest ∧ rest = b ++ tail ∧
      build hash d raw prev fuel = some (vs,h,i,a,b,data,last,k) := by
  simp only [ProductTable.load,ProductInputs.start,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨xs,u,n,t,z,parts,out⟩,⟨⟨ys,v,j,s⟩,mix,⟨p,_⟩,front,⟨w,zs,res⟩,step,
    ⟨lo,hi,pos⟩,split,eq⟩,b',place,eq'⟩ := ok
  cases eq
  cases eq'
  dsimp only at step split place
  have lower := (agreed (hash := hash) step).monotone (checked.mpr step)
  obtain ⟨a,rfl,first⟩ := MixPrefix.recovered mix seen (Nat.le_trans lower room)
  obtain ⟨_,cap,count,_,_⟩ := MixPrefix.consumed first
  rw [QueryStream.appended,Bool.and_eq_true] at seen
  obtain ⟨b,eq,second⟩ := recovered (fuel := fuel-a.length) step seen.2 (by omega)
  refine ⟨a,b,rfl,eq,?_⟩
  simp only [build,bind,Option.bind_eq_some_iff]
  exact ⟨_,first,_,front,_,second,_,split,_,place,rfl⟩

end
end ProductPrefix
