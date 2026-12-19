import EmbeddingWire

/-! Derive the inputs in groups of 32 from the ordered paths.
The 512th token is the last caller-supplied word. -/
namespace DecoderEntry
open FieldStream (Block Tape)
open EmbeddingWire (Row)
open QueryStream (Hash)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

variable {R : Type}

def divide : Nat → List R → List (List R)
  | 0, xs => [xs]
  | n+1, xs => xs.take 32 :: divide n (xs.drop 32)

theorem ordered (n : Nat) (xs : List R) : (divide n xs).flatten = xs := by
  induction n generalizing xs with
  | zero => simp [divide]
  | succ n ih =>
    rw [divide,List.flatten_cons,ih,List.take_append_drop]

theorem sizes (n : Nat) (xs : List R) (len : xs.length = 32*n + 31) :
    (divide n xs).map List.length = List.replicate n 32 ++ [31] := by
  induction n generalizing xs with
  | zero => simp [divide,len]
  | succ n ih =>
    rw [divide,List.map_cons,List.replicate_succ,List.cons_append,List.length_take]
    rw [Nat.min_eq_left (by omega),ih]
    rw [List.length_drop]
    omega

def start (hash : Hash) (root : Block) (ids : List Nat) (parts : List ByteArray)
    (init : Nat → Row → R) : Option (List (List R) × Tape) := do
  let (rows,t) ← EmbeddingWire.batch hash root ids.dropLast parts
  return (divide 31 (List.zipWith init ids.dropLast rows),t)

theorem entered {hash : Hash} {root : Block} {ids : List Nat} {parts : List ByteArray}
    {init : Nat → Row → R} {input : List (List R)} {t : Tape}
    (ok : start hash root ids parts init = some (input,t)) :
    ∃ rows, EmbeddingWire.batch hash root ids.dropLast parts = some (rows,t) ∧
      input = divide 31 (List.zipWith init ids.dropLast rows) := by
  unfold start at ok
  cases h : EmbeddingWire.batch hash root ids.dropLast parts with
  | none => rw [h] at ok; cases ok
  | some p =>
    obtain ⟨rows,u⟩ := p
    rw [h] at ok
    cases ok
    exact ⟨rows,rfl,rfl⟩

def feedback (ids predictions : List Nat) : Bool :=
  ids.length == 1024 && predictions.length == 1023 &&
    ids.drop 512 == predictions.drop 511

theorem suffix {ids predictions : List Nat} :
    feedback ids predictions = true ↔ ids.length = 1024 ∧
      predictions.length = 1023 ∧ ids.drop 512 = predictions.drop 511 := by
  simp only [feedback,Bool.and_eq_true,beq_iff_eq,and_assoc]

theorem atPosition {ids predictions : List Nat} (ok : feedback ids predictions = true)
    (i : Nat) (lo : 511 ≤ i) : ids[i+1]? = predictions[i]? := by
  have eq := congrArg (fun xs => xs[i-511]?) (suffix.mp ok).2.2
  change (ids.drop 512)[i-511]? = (predictions.drop 511)[i-511]? at eq
  rw [List.getElem?_drop,List.getElem?_drop,show 512+(i-511) = i+1 by omega,
    show 511+(i-511) = i by omega] at eq
  exact eq

end
end DecoderEntry
