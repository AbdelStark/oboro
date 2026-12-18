import ParcelStream

/-! OBIO v1 on a contiguous byte array. Only query draws, shapes and
recorded hash calls come from outside the opening. -/
namespace SuffixStream
open FieldStream (Block Tape put)
open CellStream (Shape)
open IndexStream (width whole tail)
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

structure Trace where
  draws : List Nat
  leaves : Tape
  parents : Tape

def header (len : Nat) := put 8 0x014f49424f ++ put 8 len

def start (b : ByteArray) : Option ByteArray := do
  let body := b.extract 16 b.size
  guard (16 ≤ b.size ∧ body.size < 2^64 ∧ b.extract 0 16 = header body.size)
  return body

def root (b : ByteArray) : Option (Block × ByteArray) :=
  if h : 64 ≤ b.size then
    some (⟨b.extract 0 64,by rw [ByteArray.size_extract]; omega⟩,b.extract 64 b.size)
  else none

def vector (m : Nat) (b : ByteArray) : Option ByteArray := do
  if h : m*64 ≤ b.size then
    let bs := ParcelStream.blocks b 0 m (by omega)
    guard ((List.ofFn bs).all fun w => (FieldStream.words w).all (· < 2147483647))
    return b.extract (m*64) b.size
  else none

def front (r : Nat) (b : ByteArray) : Option ByteArray := do
  let body ← start b
  vector (29 + 2*r + 1) body

def part (s : Shape) (src : Nat) (k : Fin 4) (h : Block) (e : Trace)
    (b : ByteArray) : Option ByteArray := do
  guard (e.draws.length = 8*whole k + tail k)
  let m := ParcelStream.span s (width k) e.draws
  guard (m ≤ b.size)
  let _ ← ParcelStream.check s (src+k.val) (width k) h e.draws
    (b.extract 0 m) e.leaves e.parents
  return b.extract m b.size

def step (s : Shape) (src : Nat) (k : Fin 3) (h : Block) (e : Trace)
    (b : ByteArray) : Option (Block × ByteArray) := do
  let (next,u) ← root b
  let v ← part s src k.castSucc h e u
  let rest ← vector 12 v
  return (next,rest)

def folded : Shape := ⟨8,1,1,256⟩

def suffix (s : Shape) (src : Nat) (h : Block) (a c d e : Trace)
    (b : ByteArray) : Option Unit := do
  let (h₁,u) ← step s src 0 h a b
  let (h₂,v) ← step folded src 1 h₁ c u
  let (h₃,w) ← step folded src 2 h₂ d v
  let xs ← vector 64 w
  let ys ← part folded src 3 h₃ e xs
  guard (ys = ByteArray.empty)

def check (r : Nat) (s : Shape) (src : Nat) (h : Block) (a c d e : Trace)
    (b : ByteArray) : Option Unit := do
  let u ← front r b
  suffix s src h a c d e u

variable {b t : ByteArray} {h z : Block} {s : Shape} {k : Fin 4} {src m : Nat}
  {a c d e : Trace}

theorem split (b : ByteArray) (m : Nat) (room : m ≤ b.size) :
    b.extract 0 m ++ b.extract m b.size = b := by
  rw [ByteArray.extract_append_extract,Nat.min_eq_left (Nat.zero_le _),Nat.max_eq_right room,
    ByteArray.extract_zero_size]

theorem started (ok : start b = some t) : b = header t.size ++ t ∧ t.size < 2^64 := by
  simp only [start,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟩,valid,done⟩ := ok
  simp [guard] at valid
  cases done
  rw [ByteArray.size_extract,Nat.min_self]
  exact ⟨by rw [← valid.2.2,split b _ valid.1],valid.2.1⟩

theorem rooted (ok : root b = some (z,t)) : b = z.val ++ t := by
  unfold root at ok
  split at ok
  · rename_i room
    cases ok
    exact (split b 64 room).symm
  · contradiction

theorem fields (ok : vector m b = some t) :
    ∃ room : 0+m*64 ≤ b.size,
    b = b.extract 0 (0+m*64) ++ t ∧
    ∀ i, ∀ x ∈ FieldStream.words (ParcelStream.blocks b 0 m room i), x < 2147483647 := by
  unfold vector at ok
  split at ok
  · rename_i room
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨⟩,valid,done⟩ := ok
    cases done
    simp [guard] at valid
    refine ⟨by omega,by rw [Nat.zero_add,split b (m*64) room],?_⟩
    intro i
    exact valid i
  · contradiction

theorem parcel (ok : part s src k h e b = some t) :
    ∃ v p, b = v ++ t ∧ ParcelStream.check s (src+k.val) (width k) h e.draws
      v e.leaves e.parents = some p ∧ e.draws.length = 8*whole k + tail k := by
  simp only [part,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟩,count,⟨⟩,room,p,result,done⟩ := ok
  cases done
  simp [guard] at count room
  exact ⟨_,p,(split b _ room).symm,result,count⟩

theorem stepped {i : Fin 3} (ok : step s src i h e b = some (z,t)) :
    ∃ u v, root b = some (z,u) ∧ part s src i.castSucc h e u = some v ∧
      vector 12 v = some t := by
  simp only [step,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨r,u⟩,start,v,check,w,read,done⟩ := ok
  cases done
  exact ⟨u,v,start,check,read⟩

theorem finished (ok : suffix s src h a c d e b = some ()) :
    ∃ h₁ u h₂ v h₃ w xs, step s src 0 h a b = some (h₁,u) ∧
      step folded src 1 h₁ c u = some (h₂,v) ∧ step folded src 2 h₂ d v = some (h₃,w) ∧
      vector 64 w = some xs ∧ part folded src 3 h₃ e xs = some ByteArray.empty := by
  simp only [suffix,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨r,u⟩,first,⟨y,v⟩,second,⟨z,w⟩,third,xs,read,t,last,end'⟩ := ok
  simp [guard] at end'
  subst t
  exact ⟨r,u,y,v,z,w,xs,first,second,third,read,last⟩

theorem checked {r : Nat} (ok : check r s src h a c d e b = some ()) :
    ∃ body u, start b = some body ∧ vector (29+2*r+1) body = some u ∧
      suffix s src h a c d e u = some () := by
  simp only [check,front,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨u,⟨body,start,pre⟩,rest⟩ := ok
  exact ⟨body,u,start,pre,rest⟩

end
end SuffixStream
