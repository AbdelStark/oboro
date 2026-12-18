import PathStream

/-! Compact public columns share one 31-bit stream across column boundaries.
Only the final octet is padded. Reject the all-ones field alias. -/
namespace CellStream
open PackingWire
open FieldStream (put Block Tape)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

def word (b : ByteArray) (i : Nat) : Nat :=
  (((bits 31).run ⟨b,i*31⟩).map Prod.fst).getD 2147483647

def unpack (n : Nat) (b : ByteArray) : Option (Array Nat) := do
  guard (b.size = (n*31+7)/8)
  let _ ← align.run ⟨b,n*31⟩
  let xs := Array.ofFn fun i : Fin n => word b i.val
  guard (xs.all (· < 2147483647))
  return xs

theorem read {b : ByteArray} {i : Nat} (valid : word b i < 2147483647) :
    BitWindow.Reads b (i*31) 31 (word b i) := by
  unfold word at valid ⊢
  cases h : (bits 31).run ⟨b,i*31⟩ with
  | none => simp [h] at valid
  | some out =>
    obtain ⟨v,t⟩ := out
    exact (BitWindow.bits_read h).1

theorem decoded {b : ByteArray} {n : Nat} {xs : Array Nat} (ok : unpack n b = some xs) :
    xs.size = n ∧ b.size = (n*31+7)/8 ∧
    BitWindow.Reads b (n*31) ((8-(n*31)%8)%8) 0 ∧
    ∀ i : Fin n, xs[i.val]? = some (word b i.val) ∧ word b i.val < 2147483647 := by
  simp only [unpack,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟩,size,⟨⟨⟩,s⟩,pad,⟨⟩,valid,eq⟩ := ok
  simp [guard] at size valid
  cases eq
  refine ⟨Array.size_ofFn,size,(BitWindow.aligned pad).1,?_⟩
  intro i
  constructor
  · simp
  · have h := Array.all_iff_forall.mp valid i.val (by simp) (by simp)
    simpa using h

structure Shape where
  high : Nat
  height : Nat
  digits : Nat
  occupied : Nat

def Shape.sent (s : Shape) := s.digits * s.occupied
def Shape.rows (s : Shape) := s.height * 2^s.high

def Shape.restore (s : Shape) (xs : Array Nat) (k p : Nat) :=
  let d := p / 2^s.high
  let r := p % 2^s.high
  if d < s.digits ∧ r < s.occupied then
    xs[k*s.sent + (d*s.occupied+r)]?.getD 2147483647
  else 0

def body (s : Shape) (xs : Array Nat) (k : Nat) : ByteArray :=
  ⟨Array.ofFn fun i : Fin (s.rows*4) =>
    (s.restore xs k (i.val/4) >>> (8*(i.val%4))).toUInt8⟩

def leaf (src rows j : Nat) (salt : Block) (words : ByteArray) :=
  "OBORO-VZP1".toUTF8 ++ put 4 src ++ put 4 rows ++ put 8 j ++
    salt.val ++ put 38 0 ++ words

structure Column where
  index : Nat
  salt : Block
  hash : Block

def calls {m : Nat} (s : Shape) (src : Nat) (xs : Array Nat) (cs : Fin m → Column) : Tape :=
  List.ofFn fun k => (leaf src s.rows (cs k).index (cs k).salt (body s xs k.val), (cs k).hash)

def check {m : Nat} (s : Shape) (src n : Nat) (root : Block) (raw : List Nat)
    (todo : List Block) (cs : Fin m → Column) (b : ByteArray) (leaves l : Tape) : Option Unit := do
  guard (src < 2^32 ∧ s.high ≤ 18 ∧ 0 < s.digits ∧ s.digits ≤ s.height ∧ s.height ≤ 8 ∧
    0 < s.occupied ∧ s.occupied ≤ 2^s.high)
  let xs ← unpack (m*s.sent) b
  PathStream.check n root raw (List.ofFn fun k => ((cs k).index,(cs k).hash)) todo l
  guard (calls s src xs cs = leaves)

theorem confirmed {m : Nat} {s : Shape} {src n : Nat} {root : Block} {raw : List Nat}
    {todo : List Block} {cs : Fin m → Column} {b : ByteArray} {leaves l : Tape}
    (ok : check s src n root raw todo cs b leaves l = some ()) :
    src < 2^32 ∧ s.high ≤ 18 ∧ s.height ≤ 8 ∧
    ∃ xs, unpack (m*s.sent) b = some xs ∧
      PathStream.check n root raw (List.ofFn fun k => ((cs k).index,(cs k).hash)) todo l =
        some () ∧ calls s src xs cs = leaves := by
  simp only [check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟩,valid,xs,read,⟨⟩,path,same⟩ := ok
  simp [guard] at valid same
  exact ⟨valid.1,valid.2.1,valid.2.2.2.2.1,xs,read,path,same⟩

end
end CellStream
