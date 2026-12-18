import PanelStream

/-! Scan the little-endian BF16 input of an indexed panel. Grid exponents
are shifted by 133 until the comparison with the signed wire descriptor. -/
namespace GridBytes
open BitWindow (little)
open PanelStream (Row)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

-- Direct indexing avoids converting the whole row to an Array for each octet.
def octet (b : ByteArray) (i : Nat) : Nat := if h : i < b.size then b[i].toNat else 0

def pair (b : ByteArray) (i : Nat) := octet b i ||| (octet b (i+1) <<< 8)

theorem load (b : ByteArray) (i : Nat) : pair b i = little b i 2 := by
  have data (j : Nat) : octet b j = (b.data[j]?.getD 0).toNat := by
    unfold octet
    split
    · next h => rw [Array.getElem?_eq_getElem (show j < b.data.size from h)]; rfl
    · next h =>
      rw [getElem?_neg b.data j (show ¬ j < b.data.size from h)]
      rfl
  simp [pair,data,little]

def words (k : Nat) (b : ByteArray) :=
  List.ofFn fun i : Fin k => Fin.ofNat 65536 (pair b (2*i.val))

theorem window (k : Nat) (b : ByteArray) :
    words k b = List.ofFn fun i : Fin k => Fin.ofNat 65536 (little b (2*i.val) 2) := by
  simp only [words,load]

def pad (m : Nat) : Nat → Nat
  | 0 => 0
  | n+1 => if 2^(n+1) ∣ m then n+1 else pad m n

def firstBit (m : Nat) :=
  m / 128 - 1 + pad (m % 128 + if m < 128 then 0 else 128) 7

def lastBit (m : Nat) := if m < 128 then m.log2 else m / 128 + 6

def mag (x : Fin 65536) := x.val % 32768

def scan (xs : List (Fin 65536)) : Option (Nat × Nat) :=
  if xs.isEmpty then none else
  let pair := xs.foldl (fun (p : Nat × Nat) v =>
    (max p.1 (mag v), min p.2 (if mag v = 0 then 65535 else mag v))) (0,65535)
  if 32640 ≤ pair.1 then none
  else if pair.2 = 65535 then some (133,1)
  else
    let l := firstBit pair.2
    let start := if pair.2 / 128 - 1 < l then xs.foldl (fun t x =>
      if mag x ≠ 0 ∧ mag x < (l+1)*128 then min t (firstBit (mag x)) else t) l else l
    some (start,1+(lastBit pair.1 - start)/7)

/-- The byte length is checked before constructing the word list. -/
def read (k : Nat) (b : ByteArray) : Option (Nat × Nat) :=
  if b.size = 2*k ∧ b.size < 2^64 then
    match scan (words k b) with
    | some (g,d) => if d ≤ 8 then some ((g+(2^32-133)) % 2^32,d) else none
    | none => none
  else none

def check (k : Nat) (r : Row) :=
  decide (read k r.input = some (r.exponent.val, r.digits.val))

theorem length (k : Nat) (b : ByteArray) : (words k b).length = k := List.length_ofFn

theorem decoded {k x n : Nat} {b : ByteArray} (ok : read k b = some (x,n)) :
    b.size = 2*k ∧ b.size < 2^64 ∧
    ∃ g, scan (words k b) = some (g,n) ∧ n ≤ 8 ∧ x = (g+(2^32-133)) % 2^32 := by
  unfold read at ok
  split at ok
  · next size =>
    split at ok
    · next g d hg =>
      split at ok
      · next cap =>
        obtain ⟨ex,nd⟩ := Prod.mk.inj (Option.some.inj ok)
        subst n
        exact ⟨size.1,size.2,g,hg,cap,ex.symm⟩
      · contradiction
    · contradiction
  · contradiction

theorem checked (k : Nat) (r : Row) (ok : check k r = true) :
    read k r.input = some (r.exponent.val,r.digits.val) := of_decide_eq_true ok

end
end GridBytes
